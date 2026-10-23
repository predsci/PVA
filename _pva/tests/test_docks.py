"""``views/docks.py`` -- ``ViewportManager``: the extra-Plotter viewport
tabs (SCHEMA § Plotter).

Fully headless -- no ``QApplication`` at all: ``ViewportManager`` is
driven against a plain-Python stub host exposing exactly the
``ViewportHost`` API it calls (``docks`` / ``add_extra`` / ``remove`` /
``raise_plotter``, mirroring ``views/viewport_host.py``), and
``views.docks.PlotViewport`` is monkeypatched with a pyvista-free
stand-in (the same recorder ``test_app.py::TestViewportManagerDockFrame``
uses against a real ``QMainWindow`` -- here the host itself is a stub,
so not even that is needed)."""

from __future__ import annotations

import pytest

from _pva.app import PvaCore, build_core
from _pva.base.nodes.plotter import XYZPlotterNode
from _pva.views.docks import ViewportManager


@pytest.fixture()
def core() -> PvaCore:
    return build_core()


class _FakeViewport:
    """Mirrors ``test_app.py::TestViewportManagerDockFrame``'s
    ``_FakeViewport`` -- every no-op method ``ViewportController.
    apply_plotter_settings`` calls on a live viewport."""

    def __init__(self, parent=None, *, frame: str = "cartesian") -> None:
        self.parent = parent
        self.frame = frame

    def set_mode_hint(self, text) -> None:
        pass

    def set_pick_chords(self, chords) -> None:
        pass

    def enable_camera_events(self, callback) -> None:
        pass

    def disable_camera_events(self) -> None:
        pass

    def set_background(self, color) -> None:
        pass

    def set_show_axes(self, show: bool) -> None:
        pass

    def set_show_sun(self, show: bool) -> None:
        pass

    def set_grid_lines(self, spec) -> None:
        pass

    def set_depth_peeling(self, enabled, peels, occlusion_ratio) -> None:
        pass

    def set_frame(self, frame: str) -> None:
        self.frame = frame


class _StubDock:
    def __init__(self, key: str, title: str) -> None:
        self.key = key
        self.title = title
        self.widget = None

    def setWindowTitle(self, title: str) -> None:
        self.title = title


class _StubHost:
    """The ``ViewportHost`` surface ``ViewportManager`` actually
    touches: ``docks``, ``main_dock``, ``add_extra``, ``remove``,
    ``raise_plotter``."""

    def __init__(self) -> None:
        self.docks: dict[int, _StubDock] = {}
        self.main_dock = _StubDock("plotter_main", "Plotter")
        self.raised: list[int | None] = []

    def add_extra(self, plotter_id: int, widget, title: str) -> _StubDock:
        dock = _StubDock(f"plotter_{plotter_id}", title)
        dock.widget = widget
        self.docks[plotter_id] = dock
        return dock

    def remove(self, plotter_id: int) -> None:
        self.docks.pop(plotter_id, None)

    def raise_plotter(self, plotter_id: int | None) -> None:
        self.raised.append(plotter_id)


@pytest.fixture(autouse=True)
def _fake_plot_viewport(monkeypatch):
    import _pva.views.docks as docks_mod

    monkeypatch.setattr(docks_mod, "PlotViewport", _FakeViewport)


class TestSyncThroughAStubHost:
    def test_sync_adds_extra_plotters(self, core: PvaCore) -> None:
        host = _StubHost()
        manager = ViewportManager(None, core.viewport_ctrl, host)
        extra_id = core.graph_model.add_node(XYZPlotterNode())
        manager.sync()
        assert extra_id in host.docks
        assert extra_id in core.viewport_ctrl.viewports

    def test_sync_drops_removed_plotters(self, core: PvaCore) -> None:
        host = _StubHost()
        manager = ViewportManager(None, core.viewport_ctrl, host)
        extra_id = core.graph_model.add_node(XYZPlotterNode())
        manager.sync()
        core.editing.confirm_delete(extra_id)
        manager.sync()
        assert extra_id not in host.docks
        assert extra_id not in core.viewport_ctrl.viewports

    def test_sync_never_adds_the_main_plotter(self, core: PvaCore) -> None:
        host = _StubHost()
        manager = ViewportManager(None, core.viewport_ctrl, host)
        main_id = core.session.main_plotter_id()
        manager.sync()
        assert main_id not in host.docks


class TestRaiseForSelection:
    def test_main_plotter_selection_raises_main(self, core: PvaCore) -> None:
        host = _StubHost()
        manager = ViewportManager(None, core.viewport_ctrl, host)
        main_id = core.session.main_plotter_id()
        manager.raise_for_selection((main_id,))
        assert host.raised == [None]

    def test_extra_plotter_selection_raises_that_extra(self, core: PvaCore) -> None:
        host = _StubHost()
        manager = ViewportManager(None, core.viewport_ctrl, host)
        extra_id = core.graph_model.add_node(XYZPlotterNode())
        manager.sync()
        manager.raise_for_selection((extra_id,))
        assert host.raised == [extra_id]

    def test_multi_selection_is_a_noop(self, core: PvaCore) -> None:
        host = _StubHost()
        manager = ViewportManager(None, core.viewport_ctrl, host)
        main_id = core.session.main_plotter_id()
        extra_id = core.graph_model.add_node(XYZPlotterNode())
        manager.sync()
        manager.raise_for_selection((main_id, extra_id))
        assert host.raised == []


class TestTitleBinding:
    def test_extra_dock_title_follows_node_title_changed(self, core: PvaCore) -> None:
        host = _StubHost()
        manager = ViewportManager(None, core.viewport_ctrl, host)
        extra_id = core.graph_model.add_node(XYZPlotterNode())
        manager.sync()
        core.graph_model.node_model(extra_id).title = "Renamed"
        assert host.docks[extra_id].title == "Renamed"

    def test_main_dock_title_follows_the_main_node(self, core: PvaCore) -> None:
        host = _StubHost()
        manager = ViewportManager(None, core.viewport_ctrl, host)
        manager.set_graph_model(core.graph_model)
        main_id = core.session.main_plotter_id()
        core.graph_model.node_model(main_id).title = "Renamed Main"
        assert host.main_dock.title == "Renamed Main"

    def test_main_dock_title_rebinds_after_main_plotter_changed(
        self, core: PvaCore
    ) -> None:
        host = _StubHost()
        manager = ViewportManager(None, core.viewport_ctrl, host)
        manager.set_graph_model(core.graph_model)
        extra_id = core.graph_model.add_node(XYZPlotterNode())
        manager.sync()

        core.editing.set_main_plotter(extra_id)
        assert host.main_dock.title == core.graph_model.node_model(extra_id).title

        core.graph_model.node_model(extra_id).title = "New Main Title"
        assert host.main_dock.title == "New Main Title"
