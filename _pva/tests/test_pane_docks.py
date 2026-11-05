"""``views/pane_docks.py`` -- the dockable bottom panes, built over a
bare ``QMainWindow`` (pyvista-free: this module and everything it
wires -- ``panes.py``, ``canvas_tab.py``, ``camera_tab.py``,
``canvas/scene.py``, ``menus.py`` -- are docstring-mentions-only for
pyvista, so the whole file runs under the ungated ``offscreen_qapp``
fixture; never import ``_pva.app`` or pyvista here)."""

from __future__ import annotations

from PySide6.QtCore import QEvent

from _pva.base import Graph
from _pva.base.layout import LAYOUT_VERSION
from _pva.models.graph import GraphModel
from _pva.models.metrics import MetricsModel
from _pva.models.terminal import TerminalModel
from _pva.views.pane_docks import PANE_KEYS, PANE_TITLES, active_pane_keys


def _build(_offscreen_qapp):
    from PySide6.QtWidgets import QGraphicsScene, QMainWindow, QWidget

    from _pva.views.canvas.scene import GraphView
    from _pva.views.pane_docks import PaneDocks

    graph = Graph()
    window = QMainWindow()
    # A real central widget, like the production app's canvas/viewport
    # splitter (``_build_layout`` runs before ``_build_pane_docks``)
    # -- probed offscreen: with no central widget at all, the
    # bottom dock area silently claims the whole window height and
    # ``resizeDocks``'s vertical split is not honored. Exposed as its
    # own attribute (not just re-read via ``window.centralWidget()``)
    # so a test can assert identity against the object *this helper*
    # installed, not merely call the same accessor twice.
    central = QWidget()
    window.setCentralWidget(central)
    window.central_widget_for_test = central
    view = GraphView(QGraphicsScene())
    docks = PaneDocks(
        GraphModel(graph),
        view,
        lambda _plotter_id: None,
        TerminalModel(),
        MetricsModel(graph),
        window,
    )
    return docks, window, view


def _close(window, qapp) -> None:
    """Explicit, deterministic teardown: ``PaneDocks`` installs itself
    as ``window``'s event filter, so an undeleted window left
    lingering across tests (``close()`` alone only hides it) can have
    Qt deliver a later event to an already Python-garbage-collected
    ``PaneDocks`` -- ``deleteLater`` + one ``processEvents`` spin
    destroys the whole window/dock/pane tree before the next test
    builds a fresh one."""
    window.close()
    window.deleteLater()
    qapp.processEvents()


class TestCameraTabKwargs:
    """``camera_views`` / ``make_camera_node`` reach the Camera tab."""

    def test_saved_views_kwargs_are_forwarded(self, offscreen_qapp) -> None:
        from PySide6.QtWidgets import QGraphicsScene, QMainWindow, QWidget

        from _pva.base.camera_views import CameraViews
        from _pva.views.canvas.scene import GraphView
        from _pva.views.pane_docks import PaneDocks

        graph = Graph()
        window = QMainWindow()
        window.setCentralWidget(QWidget())
        store = CameraViews(autosave=False)

        def make(_plotter_id):
            return None

        docks = PaneDocks(
            GraphModel(graph),
            GraphView(QGraphicsScene()),
            lambda _plotter_id: None,
            TerminalModel(),
            MetricsModel(graph),
            window,
            camera_views=store,
            make_camera_node=make,
        )
        assert docks.camera_tab._camera_views is store
        assert docks.camera_tab._make_camera_node is make
        _close(window, offscreen_qapp)


class TestSetPaneEnabled:
    """The optional Audio pane is added and removed at runtime."""

    def test_enabling_adds_a_sixth_dock_tabified_with_metrics(
        self, offscreen_qapp
    ) -> None:
        docks, window, _view = _build(offscreen_qapp)
        assert "audio" not in docks.docks
        docks.set_pane_enabled("audio", True)
        assert tuple(docks.docks) == PANE_KEYS
        assert len(docks.docks) == 6
        audio = docks.docks["audio"]
        assert docks.audio_pane is not None
        assert audio.widget() is docks.audio_pane
        metrics = docks.docks["metrics"]
        assert audio in window.tabifiedDockWidgets(metrics)
        assert set(window.tabifiedDockWidgets(metrics)) == {
            docks.docks["canvas"],
            docks.docks["camera"],
            audio,
        }
        _close(window, offscreen_qapp)

    def test_disabling_removes_the_dock_and_stops_playback(
        self, offscreen_qapp, monkeypatch
    ) -> None:
        from _pva.views.audio_pane import AudioPane

        stopped: list[bool] = []
        original = AudioPane.stop
        monkeypatch.setattr(
            AudioPane, "stop", lambda self: (stopped.append(True), original(self))
        )
        docks, window, _view = _build(offscreen_qapp)
        docks.set_pane_enabled("audio", True)
        audio = docks.docks["audio"]
        docks.set_pane_enabled("audio", False)
        assert "audio" not in docks.docks
        assert docks.audio_pane is None
        assert stopped == [True]
        offscreen_qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert audio not in window.findChildren(type(audio))
        assert tuple(docks.docks) == active_pane_keys()
        _close(window, offscreen_qapp)

    def test_idempotent(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        docks.set_pane_enabled("audio", False)
        assert len(docks.docks) == 5
        docks.set_pane_enabled("audio", True)
        first = docks.docks["audio"]
        docks.set_pane_enabled("audio", True)
        assert docks.docks["audio"] is first
        assert len(docks.docks) == 6
        _close(window, offscreen_qapp)

    def test_a_pane_added_later_follows_the_graph_model(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        fresh = GraphModel(Graph())
        docks.rebind(fresh, MetricsModel(Graph()))
        docks.set_pane_enabled("audio", True)
        assert docks.audio_pane._graph_model is fresh
        _close(window, offscreen_qapp)

    def test_a_saved_slot_is_reused_when_enabled(self, offscreen_qapp) -> None:
        from PySide6.QtCore import Qt

        # A layout saved with Audio standing alone, restored into a
        # window that launched without it: enabling the pane takes the
        # saved slot instead of joining the Metrics tab group.
        docks, window, _view = _build(offscreen_qapp)
        docks.set_pane_enabled("audio", True)
        audio = docks.docks["audio"]
        window.removeDockWidget(audio)
        window.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, audio)
        audio.show()
        window.resize(1200, 800)
        window.show()
        offscreen_qapp.processEvents()
        state = window.saveState(LAYOUT_VERSION)
        _close(window, offscreen_qapp)

        docks, window, _view = _build(offscreen_qapp)
        window.resize(1200, 800)
        window.show()
        offscreen_qapp.processEvents()
        assert window.restoreState(state, LAYOUT_VERSION)
        docks.set_pane_enabled("audio", True)
        audio = docks.docks["audio"]
        assert audio not in window.tabifiedDockWidgets(docks.docks["metrics"])
        _close(window, offscreen_qapp)

    def test_required_panes_are_not_optional(self, offscreen_qapp) -> None:
        import pytest

        docks, window, _view = _build(offscreen_qapp)
        with pytest.raises(KeyError):
            docks.set_pane_enabled("terminal", False)
        _close(window, offscreen_qapp)


class TestDefaultLayout:
    """Parameters | Terminal | one tab group [Metrics, Canvas, Camera]
    (Metrics current) -- the default arrangement (plan "Verified
    facts")."""

    def test_keys_match_active_pane_keys(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        assert tuple(docks.docks) == active_pane_keys()
        _close(window, offscreen_qapp)

    def test_audio_pane_absent_by_default(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        assert len(docks.docks) == 5
        assert "audio" not in docks.docks
        assert docks.audio_pane is None
        _close(window, offscreen_qapp)

    def test_audio_pane_present_with_the_feature(
        self, offscreen_qapp, sonification
    ) -> None:
        docks, window, _view = _build(offscreen_qapp)
        assert tuple(docks.docks) == PANE_KEYS
        assert len(docks.docks) == 6
        assert docks.audio_pane is not None
        assert docks.docks["audio"].widget() is docks.audio_pane
        _close(window, offscreen_qapp)

    def test_every_dock_starts_in_the_bottom_area(self, offscreen_qapp) -> None:
        from PySide6.QtCore import Qt

        docks, window, _view = _build(offscreen_qapp)
        for dock in docks.docks.values():
            assert window.dockWidgetArea(dock) == Qt.DockWidgetArea.BottomDockWidgetArea
        _close(window, offscreen_qapp)

    def test_metrics_canvas_camera_are_tabified(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        metrics = docks.docks["metrics"]
        canvas = docks.docks["canvas"]
        camera = docks.docks["camera"]
        assert set(window.tabifiedDockWidgets(metrics)) == {canvas, camera}
        _close(window, offscreen_qapp)

    def test_audio_joins_the_tab_group_with_the_feature(
        self, offscreen_qapp, sonification
    ) -> None:
        docks, window, _view = _build(offscreen_qapp)
        metrics = docks.docks["metrics"]
        canvas = docks.docks["canvas"]
        camera = docks.docks["camera"]
        audio = docks.docks["audio"]
        assert set(window.tabifiedDockWidgets(metrics)) == {canvas, camera, audio}
        _close(window, offscreen_qapp)

    def test_parameters_is_not_tabified(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        assert window.tabifiedDockWidgets(docks.docks["parameters"]) == []
        _close(window, offscreen_qapp)

    def test_tab_position_is_north(self, offscreen_qapp) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QTabWidget

        docks, window, _view = _build(offscreen_qapp)
        assert (
            window.tabPosition(Qt.DockWidgetArea.BottomDockWidgetArea)
            == QTabWidget.TabPosition.North
        )
        _close(window, offscreen_qapp)

    def test_bottom_right_corner_is_the_right_dock_area(self, offscreen_qapp) -> None:
        from PySide6.QtCore import Qt

        docks, window, _view = _build(offscreen_qapp)
        assert (
            window.corner(Qt.Corner.BottomRightCorner)
            == Qt.DockWidgetArea.RightDockWidgetArea
        )
        _close(window, offscreen_qapp)

    def test_document_mode_is_set(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        assert window.documentMode() is True
        _close(window, offscreen_qapp)

    def test_dock_options_allow_tabs_but_not_nesting(self, offscreen_qapp) -> None:
        from PySide6.QtWidgets import QMainWindow

        docks, window, _view = _build(offscreen_qapp)
        options = window.dockOptions()
        assert options & QMainWindow.DockOption.AllowTabbedDocks
        # Tabs can be dragged out of the tab bar to float.
        assert options & QMainWindow.DockOption.GroupedDragging
        assert not (options & QMainWindow.DockOption.AllowNestedDocks)
        _close(window, offscreen_qapp)

    def test_every_dock_is_floatable_movable_closable(self, offscreen_qapp) -> None:
        from PySide6.QtWidgets import QDockWidget

        docks, window, _view = _build(offscreen_qapp)
        wanted = (
            QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        for dock in docks.docks.values():
            assert dock.features() & wanted == wanted
        _close(window, offscreen_qapp)

    def test_allowed_areas_are_bottom_only(self, offscreen_qapp) -> None:
        from PySide6.QtCore import Qt

        docks, window, _view = _build(offscreen_qapp)
        for dock in docks.docks.values():
            assert dock.allowedAreas() == Qt.DockWidgetArea.BottomDockWidgetArea
        _close(window, offscreen_qapp)

    def test_metrics_is_the_current_tab_after_show(self, offscreen_qapp) -> None:
        """Metrics is the tab group's current page after show.

        Probed offscreen (PySide6 6.11.1): ``QDockWidget.isVisible()``
        does **not** distinguish a tab group's current member from its
        other members under the ``offscreen`` QPA platform (every
        tabified dock reports visible) -- unlike the plan's "Verified
        facts" note, which the ``return_to_tabs`` candidate filter
        correctly avoids relying on regardless. The tab bar's own
        ``currentIndex``/``tabText`` (also used by ``TestTitleBars``)
        is the reliable signal here."""
        from PySide6.QtWidgets import QTabBar

        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()
        bars = [
            b for b in window.findChildren(QTabBar) if b.parent() is window and b.count()
        ]
        assert bars
        bar = bars[0]
        assert bar.tabText(bar.currentIndex()) == docks.docks["metrics"].windowTitle()
        _close(window, offscreen_qapp)

    def test_default_widths_and_height_match_app_splits(self, offscreen_qapp) -> None:
        from PySide6.QtWidgets import QStyle

        from _pva.views.style import APP

        docks, window, _view = _build(offscreen_qapp)
        window.resize(int(APP["window_width"]), int(APP["window_height"]))
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()
        sep = window.style().pixelMetric(QStyle.PixelMetric.PM_DockWidgetSeparatorExtent)
        tolerance = max(sep, 1) * 4
        p = docks.docks["parameters"]
        t = docks.docks["terminal"]
        m = docks.docks["metrics"]
        assert abs(p.width() - int(APP["parameter_split"])) <= tolerance
        assert abs(t.width() - int(APP["terminal_split"])) <= tolerance
        assert abs(m.width() - int(APP["metrics_split"])) <= tolerance
        assert abs(p.height() - int(APP["lower_split"])) <= tolerance
        _close(window, offscreen_qapp)

    def test_central_widget_is_untouched(self, offscreen_qapp) -> None:
        # PaneDocks touches only the bottom dock area -- the window's
        # existing central widget (production: the canvas/viewport
        # splitter, ``_build_layout``) is left exactly as constructed
        # (identity against the widget ``_build`` installed, not a
        # tautological re-read of ``centralWidget()`` against itself).
        docks, window, _view = _build(offscreen_qapp)
        central = window.central_widget_for_test
        assert window.centralWidget() is central

        docks.reset_layout()
        assert window.centralWidget() is central
        _close(window, offscreen_qapp)


class TestTitleBars:
    def test_title_bar_widget_is_pane_header(self, offscreen_qapp) -> None:
        # The default layout already tabifies metrics/canvas/camera,
        # whose title bar widget is now the blank placeholder
        # (TestTabbedHeaders) -- every dock still *owns* a PaneHeader
        # (``dock.header``) regardless of which widget is currently
        # installed.
        from _pva.views.panes import PaneHeader

        docks, window, _view = _build(offscreen_qapp)
        for dock in docks.docks.values():
            assert isinstance(dock.header, PaneHeader)
        assert isinstance(docks.docks["parameters"].titleBarWidget(), PaneHeader)
        assert isinstance(docks.docks["terminal"].titleBarWidget(), PaneHeader)
        _close(window, offscreen_qapp)

    def test_header_text_matches_pane_titles(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        for key, dock in docks.docks.items():
            assert dock.header.text() == PANE_TITLES[key]
        _close(window, offscreen_qapp)

    def test_show_selection_updates_title_and_header(self, offscreen_qapp) -> None:
        from _pva.views.panes import parameter_header_text

        docks, window, _view = _build(offscreen_qapp)
        docks.parameter_pane.show_selection(3)
        expected = parameter_header_text("multi", count=3)
        assert docks.docks["parameters"].windowTitle() == expected
        assert docks.docks["parameters"].header.text() == expected
        _close(window, offscreen_qapp)

    def test_clear_updates_title_and_header(self, offscreen_qapp) -> None:
        from _pva.views.panes import parameter_header_text

        docks, window, _view = _build(offscreen_qapp)
        docks.parameter_pane.show_selection(3)
        docks.parameter_pane.clear()
        expected = parameter_header_text("empty")
        assert docks.docks["parameters"].windowTitle() == expected
        assert docks.docks["parameters"].header.text() == expected
        _close(window, offscreen_qapp)

    def test_tab_text_follows_window_title_after_show(self, offscreen_qapp) -> None:
        from PySide6.QtWidgets import QTabBar

        from _pva.views.panes import parameter_header_text

        docks, window, _view = _build(offscreen_qapp)
        window.tabifyDockWidget(docks.docks["metrics"], docks.docks["parameters"])
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        docks.parameter_pane.show_node(1, "Sphere", None)
        offscreen_qapp.processEvents()

        expected = parameter_header_text("node", "Sphere")
        bars = [b for b in window.findChildren(QTabBar) if b.parent() is window]
        texts = [bar.tabText(i) for bar in bars for i in range(bar.count())]
        assert expected in texts
        _close(window, offscreen_qapp)


class TestReturnToTabs:
    """Closing a pane never hides it: it re-docks (if floating) and
    joins the tab group."""

    def test_close_docked_parameters_joins_metrics_group(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        parameters = docks.docks["parameters"]
        terminal = docks.docks["terminal"]
        metrics = docks.docks["metrics"]
        parameters.close()
        offscreen_qapp.processEvents()

        assert parameters in window.tabifiedDockWidgets(metrics)
        assert parameters.isFloating() is False
        assert not parameters.isHidden()
        # Terminal's own group (it had none) is unaffected.
        assert window.tabifiedDockWidgets(terminal) == []
        _close(window, offscreen_qapp)

    def test_close_floating_terminal_redocks_into_the_group(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        terminal = docks.docks["terminal"]
        metrics = docks.docks["metrics"]
        terminal.setFloating(True)
        offscreen_qapp.processEvents()
        terminal.close()
        offscreen_qapp.processEvents()

        assert terminal.isFloating() is False
        assert terminal in window.tabifiedDockWidgets(metrics)
        assert not terminal.isHidden()
        _close(window, offscreen_qapp)

    def test_close_a_group_member_stays_in_group_and_current(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        canvas = docks.docks["canvas"]
        metrics = docks.docks["metrics"]
        canvas.close()
        offscreen_qapp.processEvents()

        assert canvas in window.tabifiedDockWidgets(metrics)
        assert canvas.isFloating() is False
        assert canvas.isVisible() is True
        assert not canvas.isHidden()
        _close(window, offscreen_qapp)

    def test_close_with_every_other_pane_floating_docks_alone_at_bottom(
        self, offscreen_qapp
    ) -> None:
        from PySide6.QtCore import Qt

        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        terminal = docks.docks["terminal"]
        for key in ("parameters", "metrics", "canvas", "camera"):
            docks.docks[key].setFloating(True)
        offscreen_qapp.processEvents()

        terminal.close()
        offscreen_qapp.processEvents()

        assert window.dockWidgetArea(terminal) == Qt.DockWidgetArea.BottomDockWidgetArea
        assert terminal.isFloating() is False
        assert not terminal.isHidden()
        _close(window, offscreen_qapp)

    def test_close_never_hides_any_pane(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        for key in active_pane_keys():
            docks.docks[key].close()
            offscreen_qapp.processEvents()
            assert not docks.docks[key].isHidden(), key
        _close(window, offscreen_qapp)


class TestRaisePane:
    def test_raise_pane_shows_a_docked_pane(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        docks.raise_pane("canvas")
        offscreen_qapp.processEvents()
        assert docks.docks["canvas"].isVisible() is True
        _close(window, offscreen_qapp)

    def test_raise_pane_activates_a_floating_pane(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        terminal = docks.docks["terminal"]
        terminal.setFloating(True)
        offscreen_qapp.processEvents()
        docks.raise_pane("terminal")
        offscreen_qapp.processEvents()
        assert terminal.isVisible() is True
        _close(window, offscreen_qapp)


class TestResetLayout:
    def test_reset_restores_the_default_arrangement(self, offscreen_qapp) -> None:
        """Perturb harder than a plain float+close: also split a pane
        OUT of the tab group (``splitDockWidget`` pulls Canvas out of
        the Metrics/Canvas/Camera group to sit beside Parameters)
        before resetting -- then check not just the grouping/areas but
        the exact widths/height too, the same tolerance
        ``test_default_widths_and_height_match_app_splits`` uses."""
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QStyle

        from _pva.views.style import APP

        docks, window, _view = _build(offscreen_qapp)
        window.resize(int(APP["window_width"]), int(APP["window_height"]))
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        terminal = docks.docks["terminal"]
        parameters = docks.docks["parameters"]
        metrics = docks.docks["metrics"]
        canvas = docks.docks["canvas"]
        camera = docks.docks["camera"]

        terminal.setFloating(True)
        parameters.close()
        offscreen_qapp.processEvents()
        window.splitDockWidget(parameters, canvas, Qt.Orientation.Horizontal)
        offscreen_qapp.processEvents()

        docks.reset_layout()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        assert terminal.isFloating() is False
        assert set(window.tabifiedDockWidgets(metrics)) == {canvas, camera}
        assert window.tabifiedDockWidgets(parameters) == []
        for dock in docks.docks.values():
            assert (
                window.dockWidgetArea(dock) == Qt.DockWidgetArea.BottomDockWidgetArea
            )

        sep = window.style().pixelMetric(QStyle.PixelMetric.PM_DockWidgetSeparatorExtent)
        tolerance = max(sep, 1) * 4
        assert abs(parameters.width() - int(APP["parameter_split"])) <= tolerance
        assert abs(terminal.width() - int(APP["terminal_split"])) <= tolerance
        assert abs(metrics.width() - int(APP["metrics_split"])) <= tolerance
        assert abs(parameters.height() - int(APP["lower_split"])) <= tolerance
        _close(window, offscreen_qapp)


class TestPersistence:
    def test_save_writes_version_and_base64(self, offscreen_qapp, tmp_path) -> None:
        import yaml

        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        path = tmp_path / "layout.yaml"
        written = docks.save_layout(path)
        assert written == path
        data = yaml.safe_load(path.read_text())
        assert data["version"] == LAYOUT_VERSION
        assert isinstance(data["geometry"], str)
        assert isinstance(data["state"], str)
        _close(window, offscreen_qapp)

    def test_restore_reproduces_floating_and_tabified_arrangement(
        self, offscreen_qapp, tmp_path
    ) -> None:
        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        terminal = docks.docks["terminal"]
        parameters = docks.docks["parameters"]

        terminal.setFloating(True)
        parameters.close()  # tabifies with metrics
        offscreen_qapp.processEvents()

        path = tmp_path / "layout.yaml"
        docks.save_layout(path)

        docks2, window2, _view2 = _build(offscreen_qapp)
        window2.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        assert docks2.restore_layout(path) is True
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        assert docks2.docks["terminal"].isFloating() is True
        assert docks2.docks["parameters"] in window2.tabifiedDockWidgets(
            docks2.docks["metrics"]
        )
        _close(window, offscreen_qapp)
        _close(window2, offscreen_qapp)

    def test_restore_missing_file_returns_false_and_keeps_default(
        self, offscreen_qapp, tmp_path
    ) -> None:
        docks, window, _view = _build(offscreen_qapp)
        assert docks.restore_layout(tmp_path / "absent.yaml") is False
        _close(window, offscreen_qapp)

    def test_restore_corrupt_file_returns_false(self, offscreen_qapp, tmp_path) -> None:
        docks, window, _view = _build(offscreen_qapp)
        path = tmp_path / "layout.yaml"
        path.write_text("not: [valid")
        assert docks.restore_layout(path) is False
        _close(window, offscreen_qapp)

    def test_restore_wrong_version_returns_false(self, offscreen_qapp, tmp_path) -> None:
        import base64

        import yaml

        docks, window, _view = _build(offscreen_qapp)
        path = tmp_path / "layout.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "version": 999,
                    "geometry": base64.b64encode(b"x").decode("ascii"),
                    "state": base64.b64encode(b"y").decode("ascii"),
                },
                sort_keys=False,
            )
        )
        assert docks.restore_layout(path) is False
        _close(window, offscreen_qapp)


class TestQuitGuard:
    """``PaneDocks.quitting`` and the close-guard it armed are gone --
    ``PaneDock.closeEvent`` now always accepts and queues
    ``return_to_tabs`` for the next event-loop turn, mirroring
    ``views/viewport_host.py``'s ``ViewportDock``. ``prepare_quit``
    keeps only its layout-save role."""

    def test_prepare_quit_writes_layout(self, offscreen_qapp) -> None:
        from _pva.base.layout import load_layout

        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        docks.prepare_quit()

        assert load_layout() is not None
        assert not hasattr(docks, "quitting")
        _close(window, offscreen_qapp)

    def test_floating_pane_close_still_returns_to_tabs(self, offscreen_qapp) -> None:
        """A plain user close of a floating pane behaves exactly as
        before the fix: the dock lands back in the tab group, not
        actually closed -- ``closeEvent`` accepts immediately then
        queues the re-dock for the next event-loop turn."""
        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        floating = docks.docks["terminal"]
        floating.setFloating(True)
        offscreen_qapp.processEvents()
        assert floating.isFloating()

        floating.close()
        offscreen_qapp.processEvents()  # run the queued return_to_tabs

        assert floating.isFloating() is False
        assert window.tabifiedDockWidgets(floating)  # rejoined a tab group
        _close(window, offscreen_qapp)

    def test_close_is_not_vetoed_by_a_floating_pane(self, offscreen_qapp) -> None:
        """A floating pane used to veto an application quit (the
        removed ``quitting``-flag design): ``QApplication.
        closeAllWindows()`` (the sweep a real quit request drives)
        aborts entirely the moment any top-level window's ``closeEvent``
        calls ``event.ignore()`` -- equivalently, the moment ``QWidget.
        close()`` on one returns ``False``.  ``PaneDock.closeEvent`` now
        always accepts, so this asserts that same contract directly.

        Deliberately does **not** call the real ``QApplication.
        closeAllWindows()`` / post a real ``QEvent.Quit`` (self-caught
        gotcha, mirroring ``test_viewport_host.py::TestQuitIsNotVetoed``):
        ``offscreen_qapp`` is one ``QApplication`` shared by the whole
        test process, so that sweep closes every top-level widget any
        earlier, unrelated test left lingering too -- it segfaulted the
        full suite (`Segmentation fault: 11`) when tried, not just this
        test's own window."""
        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        floating = docks.docks["terminal"]
        floating.setFloating(True)
        offscreen_qapp.processEvents()
        assert floating.isFloating()

        assert floating.close() is True
        assert window.close() is True
        offscreen_qapp.processEvents()  # let the queued return_to_tabs run
        _close(window, offscreen_qapp)


class TestTabBarPolish:
    def test_tab_bars_expand_and_take_the_header_font(self, offscreen_qapp) -> None:
        from PySide6.QtWidgets import QTabBar

        from _pva.views.style import canvas_font

        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        bars = [b for b in window.findChildren(QTabBar) if b.parent() is window]
        assert bars
        font = canvas_font("header")
        for bar in bars:
            assert bar.expanding() is True
            assert bar.font().bold() == font.bold()
            assert bar.font().pointSizeF() == font.pointSizeF()
        _close(window, offscreen_qapp)

    def test_header_heights_match_the_tab_bar(self, offscreen_qapp) -> None:
        from PySide6.QtWidgets import QTabBar

        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        bars = [
            b for b in window.findChildren(QTabBar) if b.parent() is window and b.count()
        ]
        assert bars
        height = bars[0].sizeHint().height()
        for dock in docks.docks.values():
            assert dock.header.height() == height
        _close(window, offscreen_qapp)

    def test_header_heights_still_match_after_closing_parameters(
        self, offscreen_qapp
    ) -> None:
        from PySide6.QtWidgets import QTabBar

        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        docks.docks["parameters"].close()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        bars = [
            b for b in window.findChildren(QTabBar) if b.parent() is window and b.count()
        ]
        assert bars
        height = bars[0].sizeHint().height()
        for dock in docks.docks.values():
            assert dock.header.height() == height
        _close(window, offscreen_qapp)


class TestTabbedHeaders:
    """A tabified dock's title bar
    is swapped down to a blank placeholder (``PaneDock.blank_title``)
    -- the dock area's own tab strip already names it -- and swapped
    back to its own ``PaneHeader`` once the dock stands alone docked.

    A first pass that only hid ``dock.header`` left
    ``QDockWidgetLayout``'s title-bar height reservation in place (it
    sizes off the *installed* widget's ``sizeHint()`` regardless of
    visibility), so a tabified pane still showed a blank strip below
    the tab. ``setTitleBarWidget`` itself already toggles
    ``header.isVisible()`` to match which widget is currently
    installed, so the plain visibility assertions below still hold;
    the added ``titleBarWidget()`` identity and content-offset checks
    are what actually confirm the space is reclaimed.

    A floating dock's title bar swaps to ``None`` instead of
    ``PaneHeader`` -- see ``test_floating_a_dock_uses_native_decorations``."""

    def test_default_layout_hides_only_the_tabified_group(
        self, offscreen_qapp
    ) -> None:
        from PySide6.QtCore import QPoint

        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        for key in ("metrics", "canvas", "camera"):
            dock = docks.docks[key]
            assert dock.header.isVisible() is False
            assert dock.titleBarWidget() is not dock.header
            assert dock.titleBarWidget() is dock.blank_title
            # The space is really reclaimed: the pane's own content
            # widget starts right at the dock's top edge.
            assert dock.widget().mapTo(dock, QPoint(0, 0)).y() == 0
        for key in ("parameters", "terminal"):
            dock = docks.docks[key]
            assert dock.header.isVisible() is True
            assert dock.titleBarWidget() is dock.header
            assert (
                dock.widget().mapTo(dock, QPoint(0, 0)).y() == dock.header.height()
            )
        _close(window, offscreen_qapp)

    def test_tabifying_a_stand_alone_dock_hides_its_header(
        self, offscreen_qapp
    ) -> None:
        from PySide6.QtCore import QPoint

        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        metrics = docks.docks["metrics"]
        parameters = docks.docks["parameters"]
        window.tabifyDockWidget(metrics, parameters)
        docks._polish_tab_bars()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        assert parameters.header.isVisible() is False
        assert parameters.titleBarWidget() is not parameters.header
        assert parameters.titleBarWidget() is parameters.blank_title
        assert parameters.widget().mapTo(parameters, QPoint(0, 0)).y() == 0
        _close(window, offscreen_qapp)

    def test_floating_a_dock_uses_native_decorations(
        self, offscreen_qapp
    ) -> None:
        """A floating dock's title-bar widget is ``None`` -- Qt then
        draws its own native window decorations
        (``QDockWidgetLayout::nativeWindowDeco``) instead of
        ``PaneHeader`` -- and ``return_to_tabs`` swaps it back to
        ``blank_title`` once the dock rejoins its tab group."""
        docks, window, _view = _build(offscreen_qapp)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        canvas = docks.docks["canvas"]
        assert canvas.titleBarWidget() is not canvas.header
        assert canvas.titleBarWidget() is canvas.blank_title

        canvas.setFloating(True)
        docks._polish_tab_bars()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        assert canvas.titleBarWidget() is None

        docks.return_to_tabs(canvas)
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()

        assert canvas.titleBarWidget() is not canvas.header
        assert canvas.titleBarWidget() is canvas.blank_title
        _close(window, offscreen_qapp)


class _StubLayout:
    def __init__(self, rect) -> None:
        self._rect = rect
        self.set_calls: list = []

    def geometry(self):
        return self._rect

    def setGeometry(self, rect) -> None:  # noqa: N802 (Qt API)
        self.set_calls.append(rect)


class _StubWindow:
    state = object()

    def __init__(self) -> None:
        from PySide6.QtCore import QRect

        self.rect = QRect(0, 0, 100, 80)
        self.stub_layout = _StubLayout(self.rect)
        self.restore_calls: list = []

    def saveState(self):  # noqa: N802 (Qt API)
        return self.state

    def restoreState(self, state) -> None:  # noqa: N802 (Qt API)
        self.restore_calls.append(state)

    def layout(self):
        return self.stub_layout


class _StubDock:
    def __init__(self, floating: bool) -> None:
        self._floating = floating

    def isFloating(self) -> bool:  # noqa: N802 (Qt API)
        return self._floating

    def isWindow(self) -> bool:  # noqa: N802 (Qt API)
        return False

    def parentWidget(self) -> None:  # noqa: N802 (Qt API)
        return None


class TestRelayoutAfterDragGate:
    """The ``restoreState(saveState())`` reset runs only on a Qt that arms
    the stale drag state; the one-pixel nudge pair runs on every Qt."""

    def _run(self, monkeypatch, armed: bool, floating: bool):
        from _pva.views import dock_polish

        monkeypatch.setattr(dock_polish, "_QT_ARMS_DRAG_STATE", armed)
        window = _StubWindow()
        result = dock_polish.relayout_after_drag(window, {"a": _StubDock(floating)})
        return window, result

    def test_armed_resets_state_and_nudges(self, monkeypatch) -> None:
        window, result = self._run(monkeypatch, armed=True, floating=True)
        assert result is True
        assert window.restore_calls == [_StubWindow.state]
        assert window.stub_layout.set_calls == [
            window.rect.adjusted(0, 0, 0, 1),
            window.rect,
        ]

    def test_unarmed_skips_reset_but_still_nudges(self, monkeypatch) -> None:
        window, result = self._run(monkeypatch, armed=False, floating=True)
        assert result is True
        assert window.restore_calls == []
        assert window.stub_layout.set_calls == [
            window.rect.adjusted(0, 0, 0, 1),
            window.rect,
        ]

    def test_nothing_floating_does_nothing(self, monkeypatch) -> None:
        window, result = self._run(monkeypatch, armed=True, floating=False)
        assert result is False
        assert window.restore_calls == []
        assert window.stub_layout.set_calls == []


class TestTabDragOut:
    """A pane tab dragged out of the bottom group leaves the window
    laying out normally (the central widget still follows a resize)."""

    def test_central_widget_follows_a_resize_after_a_tab_drag_out(
        self, offscreen_qapp
    ) -> None:
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QTabBar

        docks, window, _view = _build(offscreen_qapp)
        window.resize(1200, 800)
        window.show()
        offscreen_qapp.processEvents()
        offscreen_qapp.processEvents()
        bar = next(
            b for b in window.findChildren(QTabBar) if b.parent() is window and b.count()
        )
        index = next(i for i in range(bar.count()) if bar.tabText(i) == "Canvas")
        start = bar.tabRect(index).center()
        button = Qt.MouseButton.LeftButton
        modifiers = Qt.KeyboardModifier.NoModifier
        QTest.mousePress(bar, button, modifiers, start)
        offscreen_qapp.processEvents()
        path = [
            start + QPoint(0, -20),
            start + QPoint(0, -80),
            start + QPoint(-200, -300),
            start + QPoint(-900, -500),
            start + QPoint(-950, -520),
        ]
        for point in path:
            QTest.mouseMove(bar, point)
            offscreen_qapp.processEvents()
        QTest.mouseRelease(bar, button, modifiers, path[-1])
        for _ in range(8):
            offscreen_qapp.processEvents()
        assert docks.docks["canvas"].isFloating()

        window.resize(1400, 900)
        for _ in range(3):
            offscreen_qapp.processEvents()
        central = window.central_widget_for_test
        assert central.width() == window.width()
        assert docks.docks["parameters"].geometry().bottom() == window.height() - 1
        _close(window, offscreen_qapp)


class TestGroupModeWiring:
    """``render_selection`` feeds the Canvas tab's
    ``set_selection_display`` before its Actions enablement -- a
    whole-group ``SelectionDisplay`` puts the tab in group mode.
    Ported from ``test_lower_strip.py`` (``LowerStrip`` retired in
    favor of ``PaneDocks``)."""

    def test_render_selection_puts_canvas_tab_in_group_mode(self, offscreen_qapp) -> None:
        from types import SimpleNamespace

        from PySide6.QtWidgets import QMainWindow

        from _pva.base.nodes.abc import Kind, PrimitiveNode
        from _pva.views.canvas.scene import GraphScene, GraphView
        from _pva.views.pane_docks import PaneDocks

        graph = Graph()
        graph_model = GraphModel(graph)

        class _Stub(PrimitiveNode):
            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        nid = graph_model.add_node(_Stub())
        gid = graph_model.add_group("G", [nid], collapsed=True)
        graph_model.select_many([nid])

        scene = GraphScene(graph_model)
        view = GraphView(scene)

        class _RecordingEditing:
            def move_group(self, group_id, dx, dy):
                return True

            def set_group_port_sides(self, group_id, input_side, output_side):
                return True

        window = QMainWindow()
        docks = PaneDocks(
            graph_model,
            view,
            lambda _plotter_id: None,
            TerminalModel(),
            MetricsModel(graph),
            window,
            editing=_RecordingEditing(),
        )
        display = SimpleNamespace(
            kind="group",
            count=1,
            title="G",
            group_id=gid,
            group_collapsed=True,
            any_grouped=True,
            any_deep=False,
            deep_copy_enabled=False,
            main_plotter_candidate=False,
        )
        docks.render_selection(display, None)

        canvas_tab = docks.canvas_tab
        assert canvas_tab._group_id() == gid
        card = scene.group_card(gid)
        assert canvas_tab.x_spin.isEnabled() is True
        assert canvas_tab.x_spin.value() == card.x()
        assert canvas_tab.input_combo.isEnabled() is True
        _close(window, offscreen_qapp)


def test_refresh_style_delegates_to_panes(offscreen_qapp) -> None:
    """Ported from ``test_panes.py``'s ``test_lower_strip_delegates_to_
    parameter_pane``."""
    docks, window, _view = _build(offscreen_qapp)
    calls: list[str] = []
    docks.parameter_pane.refresh_style = lambda: calls.append("parameter")
    docks.terminal_pane.refresh_style = lambda: calls.append("terminal")
    docks.canvas_tab.refresh_style = lambda: calls.append("canvas")
    docks.refresh_style()
    assert "parameter" in calls
    assert "terminal" in calls
    assert "canvas" in calls
    _close(window, offscreen_qapp)


def test_enablement_for_moved() -> None:
    """``enablement_for`` moved verbatim from ``lower_strip.py`` into
    ``pane_docks.py`` -- still a thin delegation onto
    :func:`~_pva.views.menus.action_enablement`."""
    from types import SimpleNamespace

    from _pva.views.menus import action_enablement
    from _pva.views.pane_docks import enablement_for

    empty = SimpleNamespace(kind="empty")
    assert enablement_for(empty) == action_enablement(0, False)

    group = SimpleNamespace(
        kind="group", count=2, any_deep=True, main_plotter_candidate=False
    )
    assert enablement_for(group) == action_enablement(
        2, True, any_grouped=True, main_plotter_candidate=False
    )

    multi = SimpleNamespace(kind="multi", count=3, any_deep=False, any_grouped=True)
    assert enablement_for(multi) == action_enablement(3, False, True)

    node = SimpleNamespace(
        kind="node", deep_copy_enabled=True, any_grouped=False, main_plotter_candidate=True
    )
    assert enablement_for(node) == action_enablement(
        1, True, False, main_plotter_candidate=True
    )


def test_on_setting_applied_rebuilds_and_refreshes_camera_for_units_keys(
    offscreen_qapp,
) -> None:
    """``on_setting_applied`` reacts to ``units.angle``/``units.length``
    by rebuilding the open parameter form
    (:meth:`~_pva.views.panes.ParameterPane.refresh_style`) and
    refreshing the Camera tab's spins
    (:meth:`~_pva.views.camera_tab.CameraTab.refresh_units`); any other
    key is a no-op for both."""
    docks, window, _view = _build(offscreen_qapp)
    calls: list[str] = []
    docks.parameter_pane.refresh_style = lambda: calls.append("parameter")
    docks.camera_tab.refresh_units = lambda: calls.append("camera")

    docks.on_setting_applied("units.angle", "rad")
    assert calls == ["parameter", "camera"]

    docks.on_setting_applied("units.length", "km")
    assert calls == ["parameter", "camera", "parameter", "camera"]

    docks.on_setting_applied("render.opacity", 0.5)
    assert calls == ["parameter", "camera", "parameter", "camera"]
    _close(window, offscreen_qapp)


def test_queued_polish_after_the_window_is_gone_is_clean(offscreen_qapp) -> None:
    import shiboken6

    docks, window, _view = _build(offscreen_qapp)
    window.show()
    offscreen_qapp.processEvents()
    docks.docks["canvas"].setFloating(True)  # queues a polish pass
    shiboken6.delete(window)
    for _ in range(3):
        offscreen_qapp.processEvents()  # must not raise


class TestTerminalUnreadBadges:
    """The Terminal pane's unread counts mirror onto its header pills
    and its dock's window title, and clear on focus / tab activation /
    ``raise_pane``."""

    @staticmethod
    def _append(docks, severity: str, n: int = 1) -> None:
        from _pva.models.terminal import LogRecord

        model = docks.terminal_pane._model
        for _ in range(n):
            model.append(LogRecord(severity, None, "app", "msg"))

    def test_badge_title_cases(self) -> None:
        from _pva.views.pane_docks import badge_title

        assert badge_title("Terminal", {}) == "Terminal"
        assert badge_title("Terminal", {"error": 0, "warning": 0, "info": 0}) == "Terminal"
        assert (
            badge_title("Terminal", {"error": 2, "warning": 1, "info": 3})
            == "Terminal ✗2 ⚠1 •3"
        )
        assert badge_title("Terminal", {"warning": 1}) == "Terminal ⚠1"

    def test_records_update_the_header_badges_and_dock_title(
        self, offscreen_qapp
    ) -> None:
        docks, window, _view = _build(offscreen_qapp)
        dock = docks.docks["terminal"]
        assert dock.windowTitle() == "Terminal"
        self._append(docks, "error", 2)
        self._append(docks, "warning")
        self._append(docks, "info", 3)
        assert dock.windowTitle() == "Terminal ✗2 ⚠1 •3"
        assert dock.header._badges["error"].text() == "2"
        assert not dock.header._badges["error"].isHidden()
        assert dock.header._badges["warning"].text() == "1"
        assert dock.header._badges["info"].text() == "3"
        _close(window, offscreen_qapp)

    def test_terminal_header_label_stays_plain_and_parameters_still_mirrors(
        self, offscreen_qapp
    ) -> None:
        docks, window, _view = _build(offscreen_qapp)
        self._append(docks, "error")
        assert docks.docks["terminal"].header._label.text() == "Terminal"
        docks.docks["parameters"].setWindowTitle("Parameters: Foo")
        assert docks.docks["parameters"].header._label.text() == "Parameters: Foo"
        _close(window, offscreen_qapp)

    def test_focus_inside_the_terminal_dock_clears(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        self._append(docks, "warning")
        docks._on_focus_changed(None, docks.terminal_pane._text)
        assert docks.terminal_pane.unread["warning"] == 0
        assert docks.docks["terminal"].windowTitle() == "Terminal"
        _close(window, offscreen_qapp)

    def test_focus_in_another_dock_does_not_clear(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        self._append(docks, "warning")
        docks._on_focus_changed(None, docks.metrics_pane)
        docks._on_focus_changed(docks.terminal_pane, None)
        assert docks.terminal_pane.unread["warning"] == 1
        _close(window, offscreen_qapp)

    def test_focus_changed_signal_is_connected(self, offscreen_qapp) -> None:
        from PySide6.QtWidgets import QApplication

        docks, window, _view = _build(offscreen_qapp)
        self._append(docks, "info")
        QApplication.instance().focusChanged.emit(None, docks.terminal_pane._text)
        assert docks.terminal_pane.unread["info"] == 0
        _close(window, offscreen_qapp)

    def test_tabified_activation_of_the_terminal_clears(self, offscreen_qapp) -> None:
        docks, window, _view = _build(offscreen_qapp)
        self._append(docks, "warning")
        window.tabifiedDockWidgetActivated.emit(docks.docks["metrics"])
        assert docks.terminal_pane.unread["warning"] == 1
        window.tabifiedDockWidgetActivated.emit(docks.docks["terminal"])
        assert docks.terminal_pane.unread["warning"] == 0
        _close(window, offscreen_qapp)

    def test_raise_pane_terminal_clears_but_other_panes_do_not(
        self, offscreen_qapp
    ) -> None:
        docks, window, _view = _build(offscreen_qapp)
        self._append(docks, "error")
        docks.raise_pane("metrics")
        assert docks.terminal_pane.unread["error"] == 1
        docks.raise_pane("terminal")
        assert docks.terminal_pane.unread["error"] == 0
        _close(window, offscreen_qapp)

    def test_record_arriving_while_the_terminal_has_focus_is_not_counted(
        self, offscreen_qapp, monkeypatch
    ) -> None:
        from PySide6.QtWidgets import QApplication

        docks, window, _view = _build(offscreen_qapp)
        text = docks.terminal_pane._text
        monkeypatch.setattr(QApplication, "focusWidget", staticmethod(lambda: text))
        self._append(docks, "error")
        assert not any(docks.terminal_pane.unread.values())
        assert docks.docks["terminal"].windowTitle() == "Terminal"
        assert all(b.isHidden() for b in docks.docks["terminal"].header._badges.values())
        monkeypatch.setattr(
            QApplication, "focusWidget", staticmethod(lambda: docks.metrics_pane)
        )
        self._append(docks, "error")
        assert docks.terminal_pane.unread["error"] == 1
        _close(window, offscreen_qapp)


class TestIndependentFloating:
    """A floating pane is an ordinary top-level window (so it can go
    behind the main window), re-applied after every Qt re-creation."""

    def _floating(self, qapp):
        docks, window, _view = _build(qapp)
        window.show()
        qapp.processEvents()
        qapp.processEvents()
        return docks, window

    def test_floating_dock_is_a_window_without_the_tool_flag(
        self, offscreen_qapp
    ) -> None:
        from PySide6.QtCore import Qt

        docks, window = self._floating(offscreen_qapp)
        terminal = docks.docks["terminal"]
        terminal.setFloating(True)
        docks._polish_tab_bars()
        offscreen_qapp.processEvents()
        flags = terminal.windowFlags()
        assert flags & Qt.WindowType.Window
        assert (flags & Qt.WindowType.WindowType_Mask) != Qt.WindowType.Tool
        assert terminal.isFloating()
        _close(window, offscreen_qapp)

    def test_docking_back_leaves_a_plain_child(self, offscreen_qapp) -> None:
        docks, window = self._floating(offscreen_qapp)
        terminal = docks.docks["terminal"]
        terminal.setFloating(True)
        docks._polish_tab_bars()
        terminal.setFloating(False)
        offscreen_qapp.processEvents()
        assert not terminal.isFloating()
        assert not terminal.isWindow()
        assert terminal.parent() is window
        _close(window, offscreen_qapp)

    def test_restore_layout_reapplies(self, offscreen_qapp, tmp_path) -> None:
        from PySide6.QtCore import Qt

        docks, window = self._floating(offscreen_qapp)
        docks.docks["terminal"].setFloating(True)
        docks._polish_tab_bars()
        path = tmp_path / "layout.yaml"
        docks.save_layout(path)
        _close(window, offscreen_qapp)

        docks, window = self._floating(offscreen_qapp)
        assert docks.restore_layout(path) is True
        terminal = docks.docks["terminal"]
        assert terminal.isFloating()
        kind = terminal.windowFlags() & Qt.WindowType.WindowType_Mask
        assert kind != Qt.WindowType.Tool
        _close(window, offscreen_qapp)

    def test_relayout_after_drag_reapplies(self, offscreen_qapp) -> None:
        from PySide6.QtCore import Qt

        from _pva.views.dock_polish import relayout_after_drag

        docks, window = self._floating(offscreen_qapp)
        terminal = docks.docks["terminal"]
        terminal.setFloating(True)
        # Put Qt's flags back, as a state restore does.
        terminal.setWindowFlags(Qt.WindowType.Tool)
        terminal.show()
        assert relayout_after_drag(window, docks.docks) is True
        kind = terminal.windowFlags() & Qt.WindowType.WindowType_Mask
        assert kind != Qt.WindowType.Tool
        _close(window, offscreen_qapp)


class TestMakeIndependent:
    def test_noop_for_a_non_window_and_a_non_tool_window(self, offscreen_qapp) -> None:
        from PySide6.QtWidgets import QWidget

        from _pva.views.floating import make_independent

        parent = QWidget()
        child = QWidget(parent)
        assert make_independent(child) is False
        plain = QWidget()
        assert make_independent(plain) is False

    def test_tool_window_changes_once_and_keeps_visibility(
        self, offscreen_qapp
    ) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QWidget

        from _pva.views.floating import is_tool_window, make_independent

        widget = QWidget(None, Qt.WindowType.Tool)
        widget.show()
        assert is_tool_window(widget)
        calls: list[str] = []
        assert (
            make_independent(
                widget,
                before=lambda: calls.append("before"),
                after=lambda: calls.append("after"),
            )
            is True
        )
        assert calls == ["before", "after"]
        assert not is_tool_window(widget)
        assert widget.isVisible()
        assert make_independent(widget) is False
        widget.close()


class TestFreeFloatingDocksGroupWindow:
    def test_a_tool_group_window_around_floating_docks_is_freed(
        self, offscreen_qapp
    ) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QDockWidget, QMainWindow, QWidget

        from _pva.views.dock_polish import free_floating_docks
        from _pva.views.floating import is_tool_window

        main = QMainWindow()
        main.show()
        # A nested QMainWindow parent (a viewport host) is never freed
        # by the group rule even when it carries the Tool flag.
        group = QMainWindow(main, Qt.WindowType.Tool)
        first, second = QDockWidget("a", group), QDockWidget("b", group)
        group.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, first)
        group.tabifyDockWidget(first, second)
        group.show()
        assert is_tool_window(group)
        # Qt's private group window is a bare Tool QWidget hosting the
        # docks dropped onto each other.
        bare = QWidget(main, Qt.WindowType.Tool)
        dock = QDockWidget("c", bare)
        bare.show()
        assert is_tool_window(bare)
        free_floating_docks({"c": dock})
        assert not is_tool_window(bare)
        assert bare.isVisible()
        free_floating_docks({"a": first, "b": second})
        assert is_tool_window(group)
        bare.close()
        group.close()
        main.close()

    def test_group_window_change_is_bracketed_by_detach_and_reattach(
        self, offscreen_qapp
    ) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QDockWidget, QMainWindow, QWidget

        from _pva.views.dock_polish import free_floating_docks
        from _pva.views.floating import is_tool_window

        log: list[tuple[str, str, bool]] = []
        holder: dict[str, QWidget] = {}

        class _LoggingDock(QDockWidget):
            def detach_widget(self) -> None:
                log.append(("detach", self.windowTitle(), is_tool_window(holder["bare"])))

            def reattach_widget(self) -> None:
                log.append(
                    ("reattach", self.windowTitle(), is_tool_window(holder["bare"]))
                )

        main = QMainWindow()
        main.show()
        bare = QWidget(main, Qt.WindowType.Tool)
        holder["bare"] = bare
        first, second = _LoggingDock("a", bare), _LoggingDock("b", bare)
        bare.show()
        assert is_tool_window(bare)
        docks = {"a": first, "b": second}
        free_floating_docks(docks)
        assert [(op, name) for op, name, _ in log] == [
            ("detach", "a"),
            ("detach", "b"),
            ("reattach", "a"),
            ("reattach", "b"),
        ]
        assert [tool for op, _, tool in log if op == "detach"] == [True, True]
        assert [tool for op, _, tool in log if op == "reattach"] == [False, False]
        assert not is_tool_window(bare)
        free_floating_docks(docks)
        assert len(log) == 4
        bare.close()
        main.close()
