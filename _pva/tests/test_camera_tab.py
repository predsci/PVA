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
from PySide6.QtCore import Qt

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


class _StubRawInteractor:
    """A minimal recorder for the raw ``vtkRenderWindowInteractor``'s
    ``AddObserver`` / ``RemoveObserver`` (priorities kept)."""

    def __init__(self) -> None:
        self.added: list[tuple[str, float, int]] = []
        self.removed: list[int] = []
        self._next_tag = 1

    def AddObserver(self, event, callback, priority=0.0):
        tag = self._next_tag
        self._next_tag += 1
        self.added.append((event, priority, tag))
        return tag

    def RemoveObserver(self, tag):
        self.removed.append(tag)


class _StubIren:
    def __init__(self) -> None:
        self.interactor = _StubRawInteractor()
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
        self.view_angle = 30.0
        self.parallel_projection = False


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
        # Mirrors ``set_los_view_embedded``, so a refill reads what a
        # live plotter would show.
        self.camera.view_angle = abs(value[3] - value[2])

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
        #: The armed letterbox aspect (``PlotViewport.letterbox_aspect``).
        self.letterbox_aspect = None
        #: ``mark_fitted`` call count.
        self.fitted = 0

    def set_letterbox(self, aspect) -> None:
        self.letterbox.append(aspect)
        self.letterbox_aspect = aspect

    def mark_fitted(self) -> None:
        self.fitted += 1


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


class TestFillAndAutoApply:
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

    def test_bind_fills_the_spins(self, offscreen_qapp, restore_style):
        from _pva.base.observer import los_to_rmin

        tab, stub = self._bound_tab()
        # The default RTP frame shows the stored (R_sun, rad, rad)
        # directly; the spin box's 3-decimal display
        # (METRICS["observer_decimals"]) needs an absolute tolerance.
        assert tab.position_spins[0].value() == pytest.approx(stub.observer_position[0])
        assert tab.position_spins[1].value() == pytest.approx(
            stub.observer_position[1], abs=1e-3
        )
        assert tab.position_spins[2].value() == pytest.approx(
            stub.observer_position[2], abs=1e-3
        )
        assert tab.focus_spins[0].value() == pytest.approx(stub.observer_focus[0])
        assert tab.p_angle_spin.value() == pytest.approx(
            stub.observer_orientation.p_angle
        )
        for spin, value in zip(tab.los_spins, stub.observer_los_view, strict=True):
            assert spin.value() == pytest.approx(value)
        expected_rmin = los_to_rmin(stub.observer_los_view, stub.observer_position[0])
        assert tab.fov_spin.value() == pytest.approx(expected_rmin, abs=1e-3)

    def test_editing_the_spins_applies_them(self, offscreen_qapp, restore_style):
        tab, stub = self._bound_tab()
        # theta/phi are entered in radians (the RTP frame default).
        for spin, value in zip(tab.position_spins, (20.0, 0.5, 0.75), strict=True):
            spin.setValue(value)
        assert stub.observer_position == pytest.approx((20.0, 0.5, 0.75))

    def test_los_edit_applies_los_view_in_los_mode(
        self, offscreen_qapp, restore_style
    ):
        tab, stub = self._bound_tab()
        self._set_focus_mode(tab, "los")
        for spin, value in zip(tab.los_spins, (-2.0, 2.0, -3.0, 3.0), strict=True):
            spin.setValue(value)
        assert stub.observer_los_view == pytest.approx((-2.0, 2.0, -3.0, 3.0))
        assert tab.apply_error.isVisible() is False

    def test_fov_edit_applies_fov_in_fov_mode(self, offscreen_qapp, restore_style):
        from _pva.base.observer import fov_to_los

        tab, stub = self._bound_tab(position=(10.0, 0.5, 0.0))
        self._set_focus_mode(tab, "fov")
        tab.fov_spin.setValue(4.0)
        assert stub.observer_los_view == pytest.approx(fov_to_los(4.0, 10.0))
        assert tab.apply_error.isVisible() is False

    def test_fov_value_error_shows_the_apply_error_label(
        self, offscreen_qapp, restore_style
    ):
        tab, _stub = self._bound_tab(position=(10.0, 0.5, 0.0))
        self._set_focus_mode(tab, "fov")
        tab.fov_spin.setValue(20.0)  # >= observer distance: raises
        assert tab.apply_error.isVisible() is True
        assert tab.apply_error.text() != ""

    def test_apply_error_clears_on_the_next_good_apply(
        self, offscreen_qapp, restore_style
    ):
        tab, _stub = self._bound_tab(position=(10.0, 0.5, 0.0))
        self._set_focus_mode(tab, "fov")
        tab.fov_spin.setValue(20.0)  # >= observer distance: raises
        assert tab.apply_error.isVisible() is True

        tab.fov_spin.setValue(4.0)
        assert tab.apply_error.isVisible() is False

    def test_bind_fills_radians_and_unit_buttons_under_the_defaults(
        self, offscreen_qapp, restore_style, settings
    ):
        settings.set("units.angle", "deg")
        tab, _stub = self._bound_tab(position=(2.0, math.pi / 2, math.pi))
        assert tab.position_spins[0].value() == pytest.approx(2.0)
        assert tab.position_spins[1].value() == pytest.approx(math.pi / 2, abs=1e-3)
        assert tab.position_spins[2].value() == pytest.approx(math.pi, abs=1e-3)
        for spin in tab.position_spins:
            assert spin.suffix() == ""
        assert [b.text() for b in tab.position_row.unit_buttons] == [
            "R_sun",
            "rad",
            "rad",
        ]
        # Only P-angle / LOS / FOV follow the Settings units.
        assert tab.p_angle_spin.suffix() == " °"
        assert tab.fov_spin.suffix() == " R☉"

    def test_apply_after_deg_override_writes_native_radians(
        self, offscreen_qapp, restore_style, settings
    ):
        tab, stub = self._bound_tab(position=(2.0, math.pi / 2, math.pi))
        tab._on_unit_picked("position", 1, "deg")
        assert tab.position_spins[1].value() == pytest.approx(90.0, abs=1e-3)
        tab._apply()
        assert stub.observer_position == pytest.approx(
            (2.0, math.pi / 2, math.pi), abs=1e-3
        )
        tab.position_spins[1].setValue(60.0)
        assert stub.observer_position[1] == pytest.approx(math.radians(60.0))

    def test_units_rad_km_before_construction_set_units_and_fill(
        self, offscreen_qapp, restore_style, settings
    ):
        import astropy.units as u

        settings.set("units.angle", "rad")
        settings.set("units.length", "km")
        tab, _stub = self._bound_tab(position=(2.0, math.pi / 2, math.pi))
        assert [b.text() for b in tab.position_row.unit_buttons] == [
            "km",
            "rad",
            "rad",
        ]
        assert tab.position_spins[0].suffix() == ""
        assert tab.p_angle_spin.suffix() == " rad"

        expected_r = (2.0 * u.Unit("R_sun")).to(u.Unit("km")).value
        assert tab.position_spins[0].value() == pytest.approx(expected_r, rel=1e-6)
        assert tab.position_spins[1].value() == pytest.approx(math.pi / 2, abs=1e-3)

    def test_refresh_units_length_rescales_r_and_angle_setting_is_ignored(
        self, offscreen_qapp, restore_style, settings
    ):
        import astropy.units as u

        tab, stub = self._bound_tab(position=(2.0, math.pi / 2, math.pi))
        # spins show 2.0 R_sun / pi/2 rad / pi rad

        settings.set("units.angle", "deg")
        settings.set("units.length", "km")
        tab.refresh_units()

        assert [b.text() for b in tab.position_row.unit_buttons] == [
            "km",
            "rad",
            "rad",
        ]
        assert tab.p_angle_spin.suffix() == " °"
        expected_r = (2.0 * u.Unit("R_sun")).to(u.Unit("km")).value
        assert tab.position_spins[0].value() == pytest.approx(expected_r, rel=1e-6)
        assert tab.position_spins[1].value() == pytest.approx(math.pi / 2, abs=1e-3)
        assert tab.position_spins[2].value() == pytest.approx(math.pi, abs=1e-3)

        # The apply still writes the native values -- unaffected by
        # the display-unit switch.
        tab._apply()
        assert stub.observer_position == pytest.approx(
            (2.0, math.pi / 2, math.pi), abs=1e-3
        )

    def test_refresh_units_keeps_a_theta_override(
        self, offscreen_qapp, restore_style, settings
    ):
        tab, _stub = self._bound_tab(position=(2.0, math.pi / 2, math.pi))
        tab._on_unit_picked("position", 1, "deg")
        settings.set("units.length", "km")
        tab.refresh_units()
        assert tab.position_row.unit_buttons[1].text() == "deg"
        assert tab.position_spins[1].value() == pytest.approx(90.0, abs=1e-3)
        assert tab.position_row.unit_buttons[0].text() == "km"

    def test_frame_combo_xyz_relabels_converts_and_does_not_apply(
        self, offscreen_qapp, restore_style, settings
    ):
        tab, stub = self._bound_tab(position=(2.0, math.pi / 2, 0.0))
        before = stub.observer_position
        applied = []
        tab._camera.apply_state = lambda *a, **k: applied.append((a, k))

        combo = tab.position_row.frame_combo
        combo.setCurrentIndex(combo.findData("xyz"))

        assert [lbl.text() for lbl in tab.position_row.labels] == ["x", "y", "z"]
        assert [b.text() for b in tab.position_row.unit_buttons] == ["R_sun"] * 3
        assert tab.position_spins[0].value() == pytest.approx(2.0, abs=1e-3)
        assert tab.position_spins[1].value() == pytest.approx(0.0, abs=1e-3)
        assert tab.position_spins[2].value() == pytest.approx(0.0, abs=1e-3)
        assert applied == []
        assert stub.observer_position == before
        # the Focus row keeps its own frame
        assert tab.focus_row.frame_combo.currentData() == "rtp"

    def test_rad_spins_show_five_decimals_and_deg_three(
        self, offscreen_qapp, restore_style, settings
    ):
        tab, _stub = self._bound_tab(position=(2.0, math.pi / 2, math.pi))
        assert [spin.decimals() for spin in tab.position_spins] == [3, 5, 5]
        tab._on_unit_picked("position", 1, "deg")
        assert [spin.decimals() for spin in tab.position_spins] == [3, 3, 5]
        combo = tab.position_row.frame_combo
        combo.setCurrentIndex(combo.findData("xyz"))
        assert [spin.decimals() for spin in tab.position_spins] == [3, 3, 3]

    def test_frame_change_clears_unit_overrides(
        self, offscreen_qapp, restore_style, settings
    ):
        tab, _stub = self._bound_tab(position=(2.0, math.pi / 2, math.pi))
        tab._on_unit_picked("position", 1, "deg")
        combo = tab.position_row.frame_combo
        combo.setCurrentIndex(combo.findData("latlon"))
        assert [b.text() for b in tab.position_row.unit_buttons] == [
            "R_sun",
            "deg",
            "deg",
        ]
        combo.setCurrentIndex(combo.findData("rtp"))
        assert [b.text() for b in tab.position_row.unit_buttons] == [
            "R_sun",
            "rad",
            "rad",
        ]

    def test_apply_from_xyz_writes_native_rtp(
        self, offscreen_qapp, restore_style, settings
    ):
        tab, stub = self._bound_tab(position=(2.0, math.pi / 2, 0.0))
        combo = tab.position_row.frame_combo
        combo.setCurrentIndex(combo.findData("xyz"))
        tab.position_spins[0].setValue(0.0)
        tab.position_spins[1].setValue(3.0)
        assert stub.observer_position == pytest.approx(
            (3.0, math.pi / 2, math.pi / 2), abs=1e-3
        )

    def test_spherical_viewport_disables_frame_combo_and_unit_buttons_and_shows_raw(
        self, offscreen_qapp, restore_style, settings
    ):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(
            gmodel, _resolver({nid: _StubViewport(stub, frame="spherical")})
        )
        for row in (tab.position_row, tab.focus_row):
            assert row.frame_combo.isEnabled() is False
            assert row.frame_combo.currentData() == "rtp"
            assert all(b.isEnabled() is False for b in row.unit_buttons)
            assert [lbl.text() for lbl in row.labels] == ["r", "θ", "φ"]
        # raw camera.position, not converted
        assert tab.position_spins[0].value() == pytest.approx(2.0)
        assert tab.position_spins[1].value() == pytest.approx(0.5)
        assert tab.position_spins[2].value() == pytest.approx(0.25)


class TestReset:
    """The Reset button, calling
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

    def test_reset_is_the_last_views_card_button(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        row = tab.views_buttons_row
        widgets = [row.itemAt(i).widget() for i in range(row.count())]
        assert [w for w in widgets if w is not None][-1] is tab.reset_button
        assert not hasattr(tab, "buttons_row")

    def test_click_calls_reset_camera_and_refills_the_spins(
        self, offscreen_qapp, restore_style
    ):
        tab, stub = self._bound_tab()
        tab.reset_button.click()
        assert stub.calls == ["reset_camera"]
        assert tab.position_spins[0].value() == pytest.approx(stub.observer_position[0])
        assert tab.position_spins[1].value() == pytest.approx(
            stub.observer_position[1], abs=1e-3
        )
        assert tab.position_spins[2].value() == pytest.approx(
            stub.observer_position[2], abs=1e-3
        )

    def test_click_clears_a_previously_shown_apply_error(
        self, offscreen_qapp, restore_style
    ):
        tab, _stub = self._bound_tab(position=(10.0, 0.5, 0.0))
        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData("fov"))
        tab.fov_spin.setValue(20.0)  # >= observer distance: raises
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
        # theta/phi are entered in radians; the seed is native.
        for spin, value in zip(tab.position_spins, (7.0, 0.5, 0.75), strict=True):
            spin.setValue(value)

        seed = tab.node_seed()
        assert seed["position"] == pytest.approx((7.0, 0.5, 0.75))

        index = tab.focus_mode_combo.findData("los")
        tab.focus_mode_combo.setCurrentIndex(index)
        seed = tab.node_seed()
        assert seed["focus_mode"] == "los"

    def test_node_seed_keys(self, offscreen_qapp, restore_style):
        tab, _stub = self._bound_tab()
        assert set(tab.node_seed()) == {
            "position",
            "p_angle",
            "focus_mode",
            "focal",
            "los_view",
            "fov_rmin",
        }


class TestDegeneratePose:
    """A degenerate pose -- the plotter's own read-back already
    non-finite, or an edit that would produce one -- shows on the
    inline ``apply_error`` label instead of clamping spin boxes to a
    ``NaN``-derived range maximum."""

    def _bound_tab(self, position=(11.0, 0.5, 1.0)):
        stub = _StubPlotter(position=position)
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))
        tab.show()
        return tab, stub

    def test_bind_on_a_nan_p_angle_leaves_spins_unchanged_without_error(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter()
        stub._p_angle = math.nan
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))
        tab.show()

        assert [spin.value() for spin in tab.position_spins] == [0.0, 0.0, 0.0]
        assert tab.apply_error.isVisible() is False

    def test_reset_on_a_nan_p_angle_shows_the_error_and_still_calls_reset_camera(
        self, offscreen_qapp, restore_style
    ):
        tab, stub = self._bound_tab()
        stub._p_angle = math.nan

        tab.reset_button.click()

        assert stub.calls == ["reset_camera"]
        assert tab.apply_error.isVisible() is True
        assert tab.apply_error.text() != ""

    def test_edit_to_position_theta_zero_shows_the_error_and_does_not_apply_it(
        self, offscreen_qapp, restore_style
    ):
        tab, stub = self._bound_tab()
        tab.position_spins[0].setValue(10.0)  # a valid edit: applied
        assert tab.apply_error.isVisible() is False

        tab.position_spins[1].setValue(0.0)  # theta 0: degenerate

        assert tab.apply_error.isVisible() is True
        assert tab.apply_error.text() != ""
        assert stub.observer_position[0] == pytest.approx(10.0)
        assert stub.observer_position[1] == pytest.approx(0.5, abs=1e-3)

    def test_node_seed_falls_back_to_fields_when_the_stub_reads_nan(
        self, offscreen_qapp, restore_style
    ):
        tab, stub = self._bound_tab()
        stub._p_angle = math.nan
        for spin, value in zip(tab.position_spins, (7.0, 0.5, 0.75), strict=True):
            spin.setValue(value)

        seed = tab.node_seed()

        assert seed["position"] == pytest.approx((7.0, 0.5, 0.75))


class TestRowOrder:
    """The Views card leads and the Plotter card follows it; the Get / Set
    / Follow controls are gone."""

    def test_views_card_leads_and_plotter_card_is_second(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)

        stack = tab.cards["plotter"].parentWidget().layout()
        assert stack.itemAt(0).widget() is tab.cards["views"]
        second = stack.itemAt(1).widget()
        assert second is tab.cards["plotter"]
        assert second.line.itemAt(0).widget() is tab.plotter_combo
        assert stack.itemAt(2).widget() is tab.cards["position"]

    def test_get_set_follow_controls_are_gone(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        assert not hasattr(tab, "get_button")
        assert not hasattr(tab, "set_button")
        assert not hasattr(tab, "follow_check")
        assert not hasattr(tab, "viewup_spins")


class TestRowCards:
    """Every row below the button row is a boxed ``ParamCard`` (the
    Parameter pane's row style): a muted title above the field line,
    stacked in declaration order; a single-editor card stretches its
    editor across the line."""

    _ORDER = (
        "views",
        "plotter",
        "position",
        "p_angle",
        "focus_mode",
        "focus",
        "los",
        "fov",
        "view_angle",
        "solar_north",
        "wheel",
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
        [("plotter", "Plotter"), ("focus_mode", "View"), ("fov", "FOV rmin")],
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
    them (buttons / Solar north); the Position / Focus / LOS vector
    rows instead share the whole line between their spins."""

    #: The cards holding a multi-widget ``QHBoxLayout`` line that ends
    #: in a spacer (``Plotter``/``P-angle``/the Focus-mode combo/``FOV
    #: rmin`` are single-editor cards, stretched instead of packed).
    _CARD_KEYS = ("solar_north",)

    def test_button_row_ends_in_a_stretch(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        row = tab.views_buttons_row
        assert row.itemAt(row.count() - 1).spacerItem() is not None

    @pytest.mark.parametrize("key", _CARD_KEYS)
    def test_row_ends_in_a_stretch(self, offscreen_qapp, restore_style, key):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        row = tab.cards[key].line
        assert row is not None, key
        assert row.itemAt(row.count() - 1).spacerItem() is not None

    @pytest.mark.parametrize("key", ("position", "focus", "los"))
    def test_vector_rows_share_the_line(self, offscreen_qapp, restore_style, key):
        from PySide6.QtWidgets import QSizePolicy

        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        row = {
            "position": tab.position_row.layout,
            "focus": tab.focus_row.layout,
            "los": tab.cards["los"].line,
        }[key]
        assert row is not None, key
        assert row.itemAt(row.count() - 1).spacerItem() is None
        spins = {
            "position": tab.position_spins,
            "focus": tab.focus_spins,
            "los": tab.los_spins,
        }[key]
        for spin in spins:
            assert spin.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Expanding
            assert row.stretch(row.indexOf(spin)) == 1


    def test_position_row_second_line_holds_combo_and_pick(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        for row in (tab.position_row, tab.focus_row):
            line = row.trailing
            assert line.itemAt(0).widget() is row.frame_combo
            assert line.itemAt(1).spacerItem() is not None
            assert line.itemAt(2).widget() is row.pick
            assert line.count() == 3
            # the card holds just the two-line widget
            assert row.frame_combo.parentWidget() is not None
        assert tab.cards["position"].line.itemAt(0).widget() is tab.position_row.widget


class TestFocusModeRows:
    """The View dropdown shows exactly one of the Focus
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

    def test_field_of_view_is_the_default_shown_card(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        assert not tab.cards["fov"].isHidden()
        assert tab.cards["los"].isHidden()
        assert tab.cards["focus"].isHidden()


class TestEditsCallApplyStateWithModeAndSolarNorth:
    """An edit forwards the View combo's current mode and the
    Solar-north checkbox's state to ``CameraObserver.apply_state``."""

    @staticmethod
    def _bound_tab_with_spy():
        stub = _StubPlotter(position=(10.0, 0.5, 0.0))
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))
        tab.show()

        calls = []
        original = tab._camera.apply_state

        def _recording(state, *, focus_mode, solar_north):
            calls.append((state, focus_mode, solar_north))
            return original(state, focus_mode=focus_mode, solar_north=solar_north)

        tab._camera.apply_state = _recording
        return tab, stub, calls

    def test_a_position_spin_edit_applies_once_with_the_field_state(
        self, offscreen_qapp, restore_style
    ):
        tab, _stub, calls = self._bound_tab_with_spy()
        tab.solar_north_check.setChecked(True)
        tab.position_spins[0].setValue(12.0)

        assert len(calls) == 1
        state, mode, solar = calls[0]
        assert mode == "fov"
        assert solar is True
        assert state.position[0] == pytest.approx(12.0)

    def test_changing_the_view_combo_applies(self, offscreen_qapp, restore_style):
        tab, _stub, calls = self._bound_tab_with_spy()
        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData("los"))

        assert [(mode, solar) for _state, mode, solar in calls] == [("los", False)]

    def test_every_pose_spin_commits_on_enter_not_per_keystroke(
        self, offscreen_qapp, restore_style
    ):
        tab, _stub, _calls = self._bound_tab_with_spy()
        for spin in (
            *tab.position_spins,
            tab.p_angle_spin,
            *tab.focus_spins,
            *tab.los_spins,
            tab.fov_spin,
        ):
            assert spin.keyboardTracking() is False


class TestNoApplyOnRefill:
    def _bound_tab_with_spy(self, *, position=(11.0, 0.5, 1.0)):
        stub = _StubPlotter(position=position)
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))
        tab.show()
        calls = []
        tab._camera.apply_state = lambda *a, **k: calls.append((a, k))
        return tab, stub, calls

    def test_a_follow_refill_applies_nothing(self, offscreen_qapp, restore_style):
        tab, stub, calls = self._bound_tab_with_spy()
        stub._position = (20.0, 1.0, 2.0)

        _name, callback, _id = stub.iren.added[-1]
        callback()

        assert tab.position_spins[0].value() == pytest.approx(20.0)
        assert calls == []

    def test_a_fill_on_bind_applies_nothing(self, offscreen_qapp, restore_style):
        stub = _StubPlotter(position=(5.0, 0.5, 1.0))
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        viewports: dict[int, _StubViewport] = {}
        tab = CameraTab(gmodel, _resolver(viewports))
        calls = []
        tab._camera.apply_state = lambda *a, **k: calls.append((a, k))

        viewports[nid] = _StubViewport(stub)
        tab.refresh_binding()

        assert tab.position_spins[0].value() == pytest.approx(5.0)
        assert tab.p_angle_spin.value() == pytest.approx(0.0)
        assert calls == []

    def test_no_plotter_bound_an_edit_neither_raises_nor_shows_an_error(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        tab.show()

        tab.position_spins[0].setValue(3.0)
        tab.fov_spin.setValue(2.0)
        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData("los"))

        assert tab.apply_error.isVisible() is False
        assert tab.apply_error.text() == ""


class TestAlwaysFollowAndFillOnBind:
    def test_follow_is_attached_on_bind_and_refills_the_fields(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter(position=(11.0, 0.5, 1.0))
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))

        assert [name for name, _cb, _id in stub.iren.added] == ["EndInteractionEvent"]
        stub._position = (30.0, 1.0, 1.0)
        stub.iren.added[0][1]()
        assert tab.position_spins[0].value() == pytest.approx(30.0)

    def test_swapping_plotters_reattaches_on_the_new_one_and_detaches_the_old(
        self, offscreen_qapp, restore_style
    ):
        stub_a = _StubPlotter()
        stub_b = _StubPlotter()
        gmodel = GraphModel(Graph())
        a = gmodel.add_node(PlotterNode())
        b = gmodel.add_node(PlotterNode())
        tab = CameraTab(
            gmodel,
            _resolver({a: _StubViewport(stub_a), b: _StubViewport(stub_b)}),
        )
        assert len(stub_a.iren.added) == 1
        old_id = stub_a.iren.added[0][2]

        tab.plotter_combo.setCurrentIndex(tab.plotter_combo.findData(b))

        assert stub_a.iren.removed == [old_id]
        assert [name for name, _cb, _id in stub_b.iren.added] == ["EndInteractionEvent"]

    def test_binding_fills_pose_spins_without_pressing_anything(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter(position=(7.0, math.pi / 2, math.pi))
        stub._p_angle = 12.0
        stub._los_view = (-2.0, 2.0, -1.0, 1.0)
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))

        assert tab.position_spins[0].value() == pytest.approx(7.0)
        assert tab.position_spins[1].value() == pytest.approx(math.pi / 2, abs=1e-3)
        assert tab.position_spins[2].value() == pytest.approx(math.pi, abs=1e-3)
        assert tab.p_angle_spin.value() == pytest.approx(12.0)
        for spin, value in zip(tab.los_spins, (-2.0, 2.0, -1.0, 1.0), strict=True):
            assert spin.value() == pytest.approx(value)
        assert tab.fov_spin.value() > 0.0


class TestViewUpIsTheCurrentCameraUp:
    def test_state_viewup_is_the_stub_cameras_current_up(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter()
        stub._viewup = (1.0, 0.25, 0.75)
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))

        assert tab._state_from_fields().viewup == pytest.approx((1.0, 0.25, 0.75))
        assert "up" not in tab.node_seed()

    def test_no_plotter_falls_back_to_the_default_viewup(
        self, offscreen_qapp, restore_style
    ):
        from _pva.views.camera_tab import _DEFAULT_VIEWUP

        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)

        assert tab._state_from_fields().viewup == _DEFAULT_VIEWUP
        assert "up" not in tab.node_seed()


class TestViewCombo:
    def test_title_items_order_and_initial_selection(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        tab = CameraTab(gmodel, lambda _id: None)
        combo = tab.focus_mode_combo

        label = tab.cards["focus_mode"].body.itemAt(0).widget()
        assert label.text() == "View"
        assert [combo.itemText(i) for i in range(combo.count())] == [
            "Field of View",
            "Line of Sight",
            "Explicit Focus",
        ]
        assert [combo.itemData(i) for i in range(combo.count())] == [
            "fov",
            "los",
            "explicit",
        ]
        assert combo.currentData() == "fov"


class TestLetterboxReachesTheViewport:
    """``_bind_current_plotter`` passes the resolved viewport's
    ``set_letterbox`` through
    to ``CameraObserver.set_plotter``, so an apply in LOS mode reaches it."""

    def test_los_edit_reaches_the_letterbox_recorder(
        self, offscreen_qapp, restore_style
    ):
        from _pva.base.observer import los_aspect

        stub = _StubPlotter(position=(10.0, 0.5, 0.0))
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        viewport = _StubViewport(stub)
        tab = CameraTab(gmodel, _resolver({nid: viewport}))
        tab.show()

        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData("los"))
        for spin, value in zip(tab.los_spins, (-4.0, 4.0, -3.0, 3.0), strict=True):
            spin.setValue(value)

        assert viewport.letterbox[-1] == los_aspect((-4.0, 4.0, -3.0, 3.0))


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
    def test_unresolvable_viewport_disables_every_control(
        self, offscreen_qapp, restore_style
    ):
        gmodel = GraphModel(Graph())
        gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, lambda _id: None)

        assert tab.reset_button.isEnabled() is False
        assert tab.focus_mode_combo.isEnabled() is False
        assert tab.fov_spin.isEnabled() is False
        # The combo itself stays enabled -- the user can pick a
        # different (docked) Plotter.
        assert tab.plotter_combo.isEnabled() is True

    def test_resolvable_viewport_enables_every_control(
        self, offscreen_qapp, restore_style
    ):
        tab, _stub = TestFillAndAutoApply()._bound_tab()
        assert tab.reset_button.isEnabled() is True


class TestSphericalViewportDisablesLosFovSolarNorth:
    """LOS/FOV, Solar north, and P-angle all need
    real solar-frame Cartesian geometry a raw (spherical) viewport does
    not have -- ``CameraObserver.apply_state``'s spherical branch
    applies none of them -- so all three are disabled outright, Focus
    forced back to Explicit Focus, rather than exposed and silently wrong."""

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
        position/focus/reset stay usable on a raw viewport."""
        tab, _stub = self._bound_tab(frame="spherical")
        assert tab.reset_button.isEnabled() is True
        for spin in (*tab.position_spins, *tab.focus_spins):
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
        assert len(stub.iren.added) == 1

        viewport.frame = "spherical"
        tab._bind_current_plotter()

        assert stub.iren.removed == []
        assert len(stub.iren.added) == 1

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
        assert tab.reset_button.isEnabled() is True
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
        assert tab.reset_button.isEnabled() is True  # not stuck disabled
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

        # Switching back restores A's remembered Solar north (the
        # terrain style is re-installed); B stays untouched.
        tab.plotter_combo.setCurrentIndex(tab.plotter_combo.findData(a))

        assert tab.solar_north_check.isChecked() is True
        assert stub_a.solar_north_calls == [True, False, True]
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


class TestPerPlotterViewMemory:
    """View mode and Solar north are remembered per Plotter, saved with
    the session through ``view_state`` / ``restore_view_states``."""

    def _two(self):
        stub_a, stub_b = _StubPlotter(), _StubPlotter()
        gmodel = GraphModel(Graph())
        a = gmodel.add_node(PlotterNode())
        b = gmodel.add_node(PlotterNode())
        tab = CameraTab(
            gmodel, _resolver({a: _StubViewport(stub_a), b: _StubViewport(stub_b)})
        )
        return tab, gmodel, a, b, stub_a, stub_b

    @staticmethod
    def _set_mode(tab, mode):
        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData(mode))

    def test_view_mode_is_remembered_per_plotter(self, offscreen_qapp, restore_style):
        tab, _g, a, b, stub_a, stub_b = self._two()
        self._set_mode(tab, "explicit")
        tab.plotter_combo.setCurrentIndex(tab.plotter_combo.findData(b))
        self._set_mode(tab, "los")
        assert tab.cards["los"].isVisibleTo(tab)

        renders = (stub_a.render_calls, stub_b.render_calls)
        tab.plotter_combo.setCurrentIndex(tab.plotter_combo.findData(a))
        assert tab.focus_mode_combo.currentData() == "explicit"
        assert tab.cards["focus"].isVisibleTo(tab)
        assert not tab.cards["los"].isVisibleTo(tab)
        # Switching applies nothing to either plotter.
        assert (stub_a.render_calls, stub_b.render_calls) == renders

        tab.plotter_combo.setCurrentIndex(tab.plotter_combo.findData(b))
        assert tab.focus_mode_combo.currentData() == "los"

    def test_view_state_defaults_and_live_values(self, offscreen_qapp, restore_style):
        tab, _g, a, b, *_ = self._two()
        # Never seen: the combo's current mode, Solar north off.
        assert tab.view_state(b) == ("fov", False, "dolly")
        self._set_mode(tab, "los")
        tab.solar_north_check.setChecked(True)
        assert tab.view_state(a) == ("los", True, "dolly")
        assert tab.view_state(b) == ("los", False, "dolly")
        self._set_mode(tab, "explicit")
        tab.plotter_combo.setCurrentIndex(tab.plotter_combo.findData(b))
        assert tab.view_state(a) == ("explicit", True, "dolly")
        assert tab.view_state(b) == ("explicit", False, "dolly")

    def test_restore_view_states_applies_to_the_bound_plotter(
        self, offscreen_qapp, restore_style
    ):
        tab, _g, a, b, stub_a, _stub_b = self._two()
        stub_a._position = (9.0, 0.0, 0.0)
        tab.restore_view_states({a: ("fov", True, "dolly"), b: ("los", False, "dolly")})
        assert tab.focus_mode_combo.currentData() == "fov"
        assert tab.solar_north_check.isChecked() is True
        assert stub_a.solar_north_calls == [True]
        assert tab.cards["fov"].isVisibleTo(tab)
        assert tab.view_state(b) == ("los", False, "dolly")
        tab.plotter_combo.setCurrentIndex(tab.plotter_combo.findData(b))
        assert tab.focus_mode_combo.currentData() == "los"

    def test_restore_view_states_prunes_unknown_ids(
        self, offscreen_qapp, restore_style
    ):
        tab, _g, a, b, *_ = self._two()
        tab.restore_view_states({a: ("fov", False, "dolly"), 999: ("los", True, "dolly")})
        assert 999 not in tab._view_states

    def test_restore_on_a_spherical_frame_stays_explicit(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(
            gmodel, _resolver({nid: _StubViewport(stub, frame="spherical")})
        )
        tab.restore_view_states({nid: ("fov", True, "dolly")})
        assert tab.focus_mode_combo.currentData() == "explicit"
        assert tab.solar_north_check.isChecked() is False
        assert tab.focus_mode_combo.isEnabled() is False
        assert stub.solar_north_calls == []

    def test_set_graph_model_clears_the_memory(self, offscreen_qapp, restore_style):
        tab, _g, a, b, *_ = self._two()
        self._set_mode(tab, "los")
        assert tab._view_states
        tab.set_graph_model(GraphModel(Graph()))
        assert tab._view_states == {}

    def test_removed_plotter_entry_is_pruned(self, offscreen_qapp, restore_style):
        tab, gmodel, a, b, *_ = self._two()
        tab.plotter_combo.setCurrentIndex(tab.plotter_combo.findData(b))
        self._set_mode(tab, "los")
        assert b in tab._view_states
        gmodel.remove_node(b)
        assert b not in tab._view_states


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
        assert tab.reset_button.isEnabled() is True


class TestPickButtons:
    """The Position/Focus ⌖ buttons (``CameraTab.position_pick`` /
    ``focus_pick``): a pick on the combo's currently-selected Plotter's
    viewport, armed through the injected ``arm_pick`` callable --
    mirrors the parameter pane's own ⌖ (``views/panes.py``); the fill
    applies the camera like any other field edit."""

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
        assert tab2.reset_button.isEnabled() is True  # sanity: viewport resolved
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
        assert focus_card.isHidden()  # Field of View is the default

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
        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData("explicit"))
        for spin, value in zip(tab.focus_spins, (9.0, 9.0, 9.0), strict=True):
            spin.setValue(value)

        tab.position_pick.click()

        assert len(arm_pick.calls) == 1
        called_nid, callback = arm_pick.calls[0]
        assert called_nid == nid

        callback((2.5, 1.0, 0.5))

        # The picked r/θ/φ (R_sun, rad, rad) show as-is in the RTP frame.
        expected = (2.5, 1.0, 0.5)
        for spin, value in zip(tab.position_spins, expected, strict=True):
            assert spin.value() == pytest.approx(value, abs=1e-3)
        for spin, value in zip(tab.focus_spins, (9.0, 9.0, 9.0), strict=True):
            assert spin.value() == pytest.approx(value)
        # The fill applied: the stub's own camera moved to the pick.
        assert stub.observer_position == pytest.approx((2.5, 1.0, 0.5), abs=1e-3)

    def test_a_position_pick_fill_applies_once(self, offscreen_qapp, restore_style):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        arm_pick = _RecordingArmPick()
        tab = CameraTab(
            gmodel, _resolver({nid: _StubViewport(stub)}), arm_pick=arm_pick
        )
        applied = []
        tab._camera.apply_state = lambda *a, **k: applied.append((a, k))

        tab.position_pick.click()
        arm_pick.calls[0][1]((2.5, 1.0, 0.5))

        assert len(applied) == 1

    def test_focus_pick_fills_focus_spins_only(self, offscreen_qapp, restore_style):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        arm_pick = _RecordingArmPick()
        tab = CameraTab(
            gmodel, _resolver({nid: _StubViewport(stub)}), arm_pick=arm_pick
        )
        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData("explicit"))
        for spin, value in zip(tab.position_spins, (9.0, 9.0, 9.0), strict=True):
            spin.setValue(value)

        tab.focus_pick.click()

        assert len(arm_pick.calls) == 1
        called_nid, callback = arm_pick.calls[0]
        assert called_nid == nid

        callback((2.5, 1.0, 0.5))

        expected = (2.5, 1.0, 0.5)
        for spin, value in zip(tab.focus_spins, expected, strict=True):
            assert spin.value() == pytest.approx(value, abs=1e-3)
        for spin, value in zip(tab.position_spins, (9.0, 9.0, 9.0), strict=True):
            assert spin.value() == pytest.approx(value)
        assert stub.observer_focus == pytest.approx((2.5, 1.0, 0.5), abs=1e-3)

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


# ---------------------------------------------------------------------------
# Views card
# ---------------------------------------------------------------------------


_POSE = {
    "position": [2.0, 0.5, 0.25],
    "focal": [0.0, 0.0, 0.0],
    "up": [0.0, 0.0, 1.0],
    "view_angle": 30.0,
    "parallel": False,
}


def _view(name: str, x: float = 3.0, *, view: str = "explicit", solar: bool = False,
          letterbox: float | None = None):
    from _pva.base.camera_views import CameraView

    return CameraView(name, dict(_POSE, position=[x, 0.0, 0.0]), view, solar, letterbox)


class _CountingPlotter(_StubPlotter):
    """A stub plotter counting writes to ``observer_position`` -- an
    apply-back from the fields would show up here."""

    def __init__(self, *args, **kwargs) -> None:
        self.position_writes = 0
        super().__init__(*args, **kwargs)

    @property
    def observer_position(self):
        return self._position

    @observer_position.setter
    def observer_position(self, value):
        self.position_writes += 1
        self._position = value


class TestViewsCard:
    def _tab(self, views=(), *, node_cb=None, plotter_cls=_StubPlotter, frame="cartesian"):
        from _pva.base.camera_views import CameraViews

        store = CameraViews(views, autosave=False)
        stub = plotter_cls()
        viewport = _StubViewport(stub, frame=frame)
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(
            gmodel,
            _resolver({nid: viewport}),
            camera_views=store,
            make_camera_node=node_cb,
        )
        tab.show()
        return tab, store, stub, viewport, nid

    @staticmethod
    def _names(tab) -> list[str]:
        return [tab.views_list.item(i).text() for i in range(tab.views_list.count())]

    def test_views_card_is_first(self, offscreen_qapp, restore_style):
        tab, *_ = self._tab()
        assert next(iter(tab.cards)) == "views"
        assert tab.cards["views"].parentWidget().layout().itemAt(0).widget() is (
            tab.cards["views"]
        )

    def test_list_rebuilds_from_store_and_keeps_selection(
        self, offscreen_qapp, restore_style
    ):
        tab, store, *_ = self._tab([_view("A"), _view("B")])
        assert self._names(tab) == ["A", "B"]
        tab.views_list.setCurrentRow(1)
        store.add(_view("C"))
        assert self._names(tab) == ["A", "B", "C"]
        assert tab.views_list.currentItem().text() == "B"
        store.remove("A")
        assert self._names(tab) == ["B", "C"]
        assert tab.views_list.currentItem().text() == "B"

    def test_save_captures_pose_view_solar_and_letterbox(
        self, offscreen_qapp, restore_style, monkeypatch
    ):
        tab, store, stub, viewport, _nid = self._tab()
        monkeypatch.setattr("_pva.views.camera_tab.ask_name", lambda *a, **k: "Corona")
        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData("los"))
        tab.solar_north_check.setChecked(True)
        viewport.letterbox_aspect = 2.0
        stub.camera.position = (7.0, 1.0, 2.0)
        tab.views_save_button.click()
        view = store.get("Corona")
        assert view is not None
        assert view.pose == {
            "position": [7.0, 1.0, 2.0],
            "focal": [0.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "view_angle": 2.0,  # the applied LOS view's |y1 - y0|
            "parallel": False,
        }
        assert view.view == "los"
        assert view.solar_north is True
        assert view.letterbox == 2.0
        assert tab.views_list.currentItem().text() == "Corona"

    def test_save_prefills_the_next_free_name(
        self, offscreen_qapp, restore_style, monkeypatch
    ):
        tab, *_ = self._tab([_view("View 1")])
        seen: dict = {}

        def _ask(parent, title, label="Name:", text=""):
            seen["text"] = text
            return None

        monkeypatch.setattr("_pva.views.camera_tab.ask_name", _ask)
        tab.views_save_button.click()
        assert seen["text"] == "View 2"

    def test_save_cancelled_adds_nothing(self, offscreen_qapp, restore_style, monkeypatch):
        tab, store, *_ = self._tab()
        monkeypatch.setattr("_pva.views.camera_tab.ask_name", lambda *a, **k: None)
        tab.views_save_button.click()
        assert len(store) == 0

    def test_save_duplicate_shows_error(self, offscreen_qapp, restore_style, monkeypatch):
        tab, store, *_ = self._tab([_view("A")])
        monkeypatch.setattr("_pva.views.camera_tab.ask_name", lambda *a, **k: "A")
        tab.views_save_button.click()
        assert len(store) == 1
        assert tab.views_error.isVisible()
        assert "'A' already exists" in tab.views_error.text()

    def test_apply_sets_pose_letterbox_fitted_and_shows_view_state(
        self, offscreen_qapp, restore_style
    ):
        tab, _store, stub, viewport, nid = self._tab(
            [_view("A", 9.0, view="los", solar=True, letterbox=1.5)]
        )
        tab.views_list.setCurrentRow(0)
        tab.views_apply_button.click()
        assert tuple(stub.camera.position) == (9.0, 0.0, 0.0)
        assert viewport.letterbox[-1] == 1.5
        assert viewport.fitted == 1
        assert stub.render_calls == 1
        assert tab.focus_mode_combo.currentData() == "los"
        assert tab.solar_north_check.isChecked() is True
        assert tab.view_state(nid) == ("los", True, "dolly")
        assert stub.solar_north_calls[-1] is True

    def test_activating_the_item_applies(self, offscreen_qapp, restore_style):
        tab, _store, stub, *_ = self._tab([_view("A", 9.0)])
        tab.views_list.itemActivated.emit(tab.views_list.item(0))
        assert tuple(stub.camera.position) == (9.0, 0.0, 0.0)

    def test_apply_on_spherical_frame_skips_view_letterbox_and_solar(
        self, offscreen_qapp, restore_style
    ):
        tab, _store, stub, viewport, _nid = self._tab(
            [_view("A", 9.0, view="los", solar=True, letterbox=1.5)], frame="spherical"
        )
        tab.views_list.setCurrentRow(0)
        tab.views_apply_button.click()
        assert tuple(stub.camera.position) == (9.0, 0.0, 0.0)
        assert viewport.fitted == 1
        assert 1.5 not in viewport.letterbox
        assert tab.focus_mode_combo.currentData() == "explicit"
        assert tab.solar_north_check.isChecked() is False

    def test_apply_refills_the_spins_without_applying_back(
        self, offscreen_qapp, restore_style
    ):
        tab, _store, stub, *_ = self._tab(
            [_view("A", 9.0)], plotter_cls=_CountingPlotter
        )
        stub._position = (6.0, 0.25, 0.5)
        tab.views_list.setCurrentRow(0)
        writes = stub.position_writes
        tab.views_apply_button.click()
        assert stub.position_writes == writes
        assert tab.position_spins[0].value() == pytest.approx(6.0)

    def test_rename_inline_commits_to_the_store(self, offscreen_qapp, restore_style):
        tab, store, *_ = self._tab([_view("A"), _view("B")])
        tab.views_list.setCurrentRow(0)
        tab.views_rename_button.click()
        assert tab._rename_in_flight is True
        tab.views_list.item(0).setText("  Alpha ")
        assert store.names() == ["Alpha", "B"]
        assert tab.views_list.item(0).text() == "Alpha"
        assert tab.views_list.item(0).data(Qt.ItemDataRole.UserRole) == "Alpha"
        tab._on_view_editor_closed()
        assert tab._rename_in_flight is False
        assert self._names(tab) == ["Alpha", "B"]

    def test_rename_to_duplicate_reverts_and_shows_error(
        self, offscreen_qapp, restore_style
    ):
        tab, store, *_ = self._tab([_view("A"), _view("B")])
        tab.views_list.item(0).setText("B")
        assert store.names() == ["A", "B"]
        assert tab.views_list.item(0).text() == "A"
        assert tab.views_error.isVisible()
        assert "'B' already exists" in tab.views_error.text()

    def test_rename_blank_reverts(self, offscreen_qapp, restore_style):
        tab, store, *_ = self._tab([_view("A")])
        tab.views_list.item(0).setText("   ")
        assert store.names() == ["A"]
        assert tab.views_list.item(0).text() == "A"
        assert "required" in tab.views_error.text()

    def test_delete_is_two_step(self, offscreen_qapp, restore_style):
        tab, store, *_ = self._tab([_view("A"), _view("B")])
        tab.views_list.setCurrentRow(0)
        tab.views_delete_button.click()
        assert store.names() == ["A", "B"]
        tab.views_delete_button.click()
        assert store.names() == ["B"]
        assert self._names(tab) == ["B"]

    def test_node_button_applies_then_calls_the_callback(
        self, offscreen_qapp, restore_style
    ):
        seen: list[tuple[int, tuple]] = []
        holder: dict = {}

        def _make(plotter_id):
            seen.append((plotter_id, tuple(holder["stub"].camera.position)))
            return 5

        tab, _store, stub, _vp, nid = self._tab([_view("A", 9.0)], node_cb=_make)
        holder["stub"] = stub
        tab.views_list.setCurrentRow(0)
        tab.views_node_button.click()
        assert seen == [(nid, (9.0, 0.0, 0.0))]

    def test_node_button_disabled_without_callback(self, offscreen_qapp, restore_style):
        tab, *_ = self._tab([_view("A")])
        tab.views_list.setCurrentRow(0)
        assert not tab.views_node_button.isEnabled()
        assert tab.views_apply_button.isEnabled()

    def test_buttons_disabled_without_a_bound_plotter(
        self, offscreen_qapp, restore_style
    ):
        from _pva.base.camera_views import CameraViews

        store = CameraViews([_view("A")], autosave=False)
        tab = CameraTab(
            GraphModel(Graph()),
            lambda _id: None,
            camera_views=store,
            make_camera_node=lambda _pid: None,
        )
        tab.views_list.setCurrentRow(0)
        assert not tab.views_save_button.isEnabled()
        assert not tab.views_apply_button.isEnabled()
        assert not tab.views_node_button.isEnabled()
        assert tab.views_rename_button.isEnabled()
        assert tab.views_delete_button.isEnabled()

    def test_recall_view_switches_plotter_and_applies(
        self, offscreen_qapp, restore_style
    ):
        from _pva.base.camera_views import CameraViews

        store = CameraViews([_view("A", 4.0), _view("B", 9.0)], autosave=False)
        gmodel = GraphModel(Graph())
        first = gmodel.add_node(PlotterNode())
        second = gmodel.add_node(PlotterNode())
        stubs = {first: _StubPlotter(), second: _StubPlotter()}
        viewports = {pid: _StubViewport(stubs[pid]) for pid in stubs}
        tab = CameraTab(gmodel, _resolver(viewports), camera_views=store)
        assert tab.plotter_combo.currentData() == first
        assert tab.recall_view(1, second) is True
        assert tab.plotter_combo.currentData() == second
        assert tuple(stubs[second].camera.position) == (9.0, 0.0, 0.0)
        assert tuple(stubs[first].camera.position) == (2.0, 0.5, 0.25)
        assert tab.views_list.currentItem().text() == "B"

    def test_recall_view_out_of_range_is_a_no_op(self, offscreen_qapp, restore_style):
        tab, _store, stub, *_ = self._tab([_view("A", 4.0)])
        assert tab.recall_view(3) is False
        assert tab.recall_view(-1) is False
        assert tuple(stub.camera.position) == (2.0, 0.5, 0.25)

    def test_default_store_is_private_and_not_persisted(
        self, offscreen_qapp, restore_style, pva_home, monkeypatch
    ):
        from _pva.base.camera_views import camera_views_path

        monkeypatch.setattr("_pva.views.camera_tab.ask_name", lambda *a, **k: "Solo")
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub)}))
        tab.views_save_button.click()
        assert tab.views_list.count() == 1
        assert not camera_views_path().exists()


class TestViewsListHeight:
    def test_views_list_reserves_six_rows(self, offscreen_qapp, restore_style):
        from _pva.base.camera_views import CameraViews

        def height_with(count: int):
            store = CameraViews(
                [_view(f"V{i}") for i in range(count)], autosave=False
            )
            tab = CameraTab(
                GraphModel(Graph()), lambda _id: None, camera_views=store
            )
            tab.show()
            return tab

        empty = height_with(0)
        one = height_with(1)
        many = height_with(10)
        font_h = empty.views_list.fontMetrics().height()
        assert empty.views_list.minimumHeight() >= 6 * font_h
        assert one.views_list.minimumHeight() >= 6 * font_h
        assert many.views_list.minimumHeight() >= 6 * font_h
        assert many.views_list.height() == one.views_list.height()
        assert many.views_list.verticalScrollBar().maximum() > 0


class TestViewAngleField:
    def _bound_tab(self, position=(11.0, 0.5, 1.0)):
        return TestFillAndAutoApply()._bound_tab(position=position)

    @staticmethod
    def _set_mode(tab, mode):
        tab.focus_mode_combo.setCurrentIndex(tab.focus_mode_combo.findData(mode))

    def test_view_angle_card_after_fov_and_in_controls(self, offscreen_qapp, restore_style):
        tab, _stub = self._bound_tab()
        keys = list(tab.cards)
        assert keys.index("view_angle") == keys.index("fov") + 1
        assert tab.cards["view_angle"].isVisibleTo(tab)
        for mode in ("los", "explicit"):
            self._set_mode(tab, mode)
            assert tab.cards["view_angle"].isVisibleTo(tab)
        assert tab.view_angle_spin in tab._controls
        assert tab.view_angle_spin not in tab._spherical_disabled

    def test_bind_fills_view_angle_in_display_unit(
        self, offscreen_qapp, restore_style, settings
    ):
        settings.set("units.angle", "deg")
        tab, _ = self._bound_tab()
        assert tab.view_angle_spin.value() == pytest.approx(30.0)
        assert tab.view_angle_spin.suffix() == " °"
        assert tab.view_angle_spin.decimals() == 3
        settings.set("units.angle", "rad")
        tab.refresh_units()
        assert tab.view_angle_spin.value() == pytest.approx(math.radians(30.0), abs=1e-5)
        assert tab.view_angle_spin.suffix() == " rad"
        assert tab.view_angle_spin.decimals() == 5

    def test_angle_spins_show_five_decimals_in_rad(
        self, offscreen_qapp, restore_style, settings
    ):
        settings.set("units.angle", "rad")
        tab, _ = self._bound_tab()
        spins = (tab.p_angle_spin, *tab.los_spins, tab.view_angle_spin)
        assert [s.decimals() for s in spins] == [5] * 6

    def test_editing_view_angle_in_explicit_applies_state_with_it(
        self, offscreen_qapp, restore_style
    ):
        tab, stub = self._bound_tab()
        self._set_mode(tab, "explicit")
        tab.view_angle_spin.setValue(12.5)
        assert stub.camera.view_angle == pytest.approx(12.5)
        assert tab.view_angle_spin.value() == pytest.approx(12.5)
        assert tab.apply_error.isVisible() is False

    def test_editing_view_angle_in_los_rescales_los_symmetrically(
        self, offscreen_qapp, restore_style
    ):
        tab, stub = self._bound_tab()
        self._set_mode(tab, "los")
        for spin, value in zip(tab.los_spins, (-2.0, 2.0, -1.0, 1.0), strict=True):
            spin.setValue(value)
        tab.view_angle_spin.setValue(4.0)
        assert [s.value() for s in tab.los_spins] == pytest.approx([-4.0, 4.0, -2.0, 2.0])
        assert stub.observer_los_view == pytest.approx((-4.0, 4.0, -2.0, 2.0))
        assert stub.camera.view_angle == pytest.approx(4.0)
        assert tab.view_angle_spin.value() == pytest.approx(4.0)

    def test_editing_view_angle_in_fov_recomputes_rmin(self, offscreen_qapp, restore_style):
        from _pva.base.observer import fov_to_los

        tab, stub = self._bound_tab(position=(10.0, 0.5, 0.0))
        self._set_mode(tab, "fov")
        tab.view_angle_spin.setValue(2 * math.degrees(math.asin(0.2)))
        assert tab.fov_spin.value() == pytest.approx(2.0, abs=1e-3)
        assert stub.observer_los_view == pytest.approx(fov_to_los(2.0, 10.0), abs=1e-2)
        assert tab.apply_error.isVisible() is False

    def test_editing_los_y_updates_the_angle_spin(self, offscreen_qapp, restore_style):
        tab, stub = self._bound_tab()
        self._set_mode(tab, "los")  # stub LOS starts (-1, 1, -1, 1)
        tab.los_spins[2].setValue(-3.0)
        assert tab.view_angle_spin.value() == pytest.approx(4.0)
        tab.los_spins[3].setValue(5.0)
        assert tab.view_angle_spin.value() == pytest.approx(8.0)
        assert stub.observer_los_view == pytest.approx((-1.0, 1.0, -3.0, 5.0))

    def test_editing_los_x_applies_without_changing_the_height(
        self, offscreen_qapp, restore_style
    ):
        tab, stub = self._bound_tab()
        self._set_mode(tab, "los")
        tab.los_spins[0].setValue(-7.0)
        assert stub.observer_los_view == pytest.approx((-7.0, 1.0, -1.0, 1.0))
        assert tab.view_angle_spin.value() == pytest.approx(2.0)

    def test_editing_rmin_updates_the_angle_spin(self, offscreen_qapp, restore_style):
        tab, _ = self._bound_tab(position=(10.0, 0.5, 0.0))
        self._set_mode(tab, "fov")
        tab.fov_spin.setValue(2.0)
        assert tab.view_angle_spin.value() == pytest.approx(
            2 * math.degrees(math.asin(0.2)), abs=1e-3
        )

    def test_bad_rmin_leaves_the_angle_spin_and_shows_the_error(
        self, offscreen_qapp, restore_style
    ):
        tab, _ = self._bound_tab(position=(10.0, 0.5, 0.0))
        self._set_mode(tab, "fov")
        before = tab.view_angle_spin.value()
        tab.fov_spin.setValue(20.0)
        assert tab.apply_error.isVisible() is True
        assert tab.view_angle_spin.value() == pytest.approx(before)

    def test_position_edit_in_fov_mode_refills_the_angle_from_the_camera(
        self, offscreen_qapp, restore_style
    ):
        tab, _ = self._bound_tab(position=(10.0, 0.5, 0.0))
        self._set_mode(tab, "fov")
        tab.fov_spin.setValue(2.0)
        tab.position_spins[0].setValue(20.0)
        assert tab.view_angle_spin.value() == pytest.approx(
            2 * math.degrees(math.asin(0.1)), abs=1e-3
        )

    def test_fov_coupling_reads_d_obs_through_the_display_frame(
        self, offscreen_qapp, restore_style
    ):
        tab, _ = self._bound_tab(position=(10.0, 0.5, 0.0))
        combo = tab.position_row.frame_combo
        combo.setCurrentIndex(combo.findData("xyz"))
        assert tab.position_spins[0].value() != pytest.approx(10.0, abs=1e-3)
        self._set_mode(tab, "fov")
        expected = 2 * math.degrees(math.asin(0.2))
        tab.fov_spin.setValue(2.0)
        assert tab.view_angle_spin.value() == pytest.approx(expected, abs=1e-3)
        tab.view_angle_spin.setValue(expected / 2)
        tab.view_angle_spin.setValue(expected)
        assert tab.fov_spin.value() == pytest.approx(2.0, abs=1e-3)

    def test_spherical_frame_keeps_view_angle_enabled(self, offscreen_qapp, restore_style):
        tab, stub = TestSphericalViewportDisablesLosFovSolarNorth()._bound_tab(
            frame="spherical"
        )
        assert tab.view_angle_spin.isEnabled() is True
        tab.view_angle_spin.setValue(12.5)
        assert stub.camera.view_angle == pytest.approx(12.5)

    def test_node_seed_keys_are_unchanged(self, offscreen_qapp, restore_style):
        tab, _ = self._bound_tab()
        assert set(tab.node_seed()) == {
            "position",
            "p_angle",
            "focus_mode",
            "focal",
            "los_view",
            "fov_rmin",
        }


class TestWheelSwitch:
    @staticmethod
    def _wheel(stub):
        return [(e, p) for e, p, _t in stub.iren.interactor.added if p == 1.0]

    def test_wheel_switch_card_after_solar_north_and_calls_set_wheel_mode(
        self, offscreen_qapp, restore_style
    ):
        tab, stub = TestFillAndAutoApply()._bound_tab()
        keys = list(tab.cards)
        assert keys.index("wheel") == keys.index("solar_north") + 1
        assert tab.wheel_check.text() == "Scroll zooms view angle"
        assert tab.wheel_check in tab._controls
        assert tab.wheel_check not in tab._spherical_disabled
        assert tab.wheel_check.isChecked() is False
        assert tab._camera.wheel_mode == "dolly"
        tab.wheel_check.setChecked(True)
        assert tab._camera.wheel_mode == "view_angle"
        assert self._wheel(stub) == [
            ("MouseWheelForwardEvent", 1.0),
            ("MouseWheelBackwardEvent", 1.0),
        ]
        tab.wheel_check.setChecked(False)
        assert tab._camera.wheel_mode == "dolly"
        assert stub.iren.interactor.removed == [
            t for _e, p, t in stub.iren.interactor.added if p == 1.0
        ]

    def test_unresolvable_viewport_disables_the_switch(self, offscreen_qapp, restore_style):
        gmodel = GraphModel(Graph())
        gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, lambda _id: None)
        assert tab.wheel_check.isEnabled() is False
        assert tab.view_angle_spin.isEnabled() is False

    def test_wheel_mode_remembered_per_plotter(self, offscreen_qapp, restore_style):
        tab, _g, a, b, stub_a, stub_b = TestPerPlotterViewMemory()._two()
        assert tab.view_state(a) == ("fov", False, "dolly")
        tab.wheel_check.setChecked(True)
        assert tab.view_state(a) == ("fov", False, "view_angle")
        assert tab.view_state(b) == ("fov", False, "dolly")
        tab.plotter_combo.setCurrentIndex(tab.plotter_combo.findData(b))
        assert tab.wheel_check.isChecked() is False
        assert tab._camera.wheel_mode == "dolly"
        assert stub_a.iren.interactor.removed[:2] == [
            t for _e, p, t in stub_a.iren.interactor.added if p == 1.0
        ]
        assert self._wheel(stub_b) == []
        tab.plotter_combo.setCurrentIndex(tab.plotter_combo.findData(a))
        assert tab.wheel_check.isChecked() is True
        assert tab._camera.wheel_mode == "view_angle"
        assert len(self._wheel(stub_a)) == 4  # re-installed on return

    def test_restore_view_states_takes_three_tuples(self, offscreen_qapp, restore_style):
        tab, _g, a, b, *_ = TestPerPlotterViewMemory()._two()
        tab.restore_view_states({a: ("los", True, "view_angle"), b: ("fov", False, "dolly")})
        assert tab.wheel_check.isChecked() is True
        assert tab._camera.wheel_mode == "view_angle"
        assert tab.view_state(a) == ("los", True, "view_angle")
        assert tab.view_state(b) == ("fov", False, "dolly")
        with pytest.raises(ValueError):
            tab.restore_view_states({a: ("los", True)})

    def test_restore_on_a_spherical_frame_applies_the_wheel_only(
        self, offscreen_qapp, restore_style
    ):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        tab = CameraTab(gmodel, _resolver({nid: _StubViewport(stub, frame="spherical")}))
        tab.restore_view_states({nid: ("fov", True, "view_angle")})
        assert tab.focus_mode_combo.currentData() == "explicit"
        assert tab.solar_north_check.isChecked() is False
        assert tab.wheel_check.isChecked() is True
        assert tab._camera.wheel_mode == "view_angle"
        assert stub.solar_north_calls == []

    def test_apply_view_keeps_the_wheel_mode(self, offscreen_qapp, restore_style):
        tab, _store, _stub, _vp, nid = TestViewsCard()._tab(
            [_view("A", 9.0, view="los", solar=True)]
        )
        tab.wheel_check.setChecked(True)
        tab.views_list.setCurrentRow(0)
        tab.views_apply_button.click()
        assert tab.wheel_check.isChecked() is True
        assert tab.view_state(nid) == ("los", True, "view_angle")

    def test_in_place_frame_flip_keeps_the_wheel_mode(self, offscreen_qapp, restore_style):
        stub = _StubPlotter()
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(PlotterNode())
        viewport = _StubViewport(stub, frame="cartesian")
        tab = CameraTab(gmodel, _resolver({nid: viewport}))
        tab.wheel_check.setChecked(True)
        viewport.frame = "spherical"
        tab._bind_current_plotter()
        assert tab.wheel_check.isChecked() is True
        assert tab.wheel_check.isEnabled() is True
        assert tab._view_states[nid] == ("explicit", False, "view_angle")
