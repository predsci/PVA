"""Tests for _pva/views/capture_ui.py: ExportMenu (SCHEMA, "Capture").

Offscreen and pyvista-free: every viewport is a recording
``FakeViewport`` stand-in, never a real ``PlotViewport``; this module
never imports ``_pva.app`` or pyvista.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from _pva.base.settings import Settings
from _pva.views.capture_ui import ExportMenu


class FakeViewport:
    """Records every ``screenshot`` call; writes a stub file unless
    ``fail`` is set, in which case it raises instead."""

    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[Path, int | None, bool | None]] = []
        self.html_calls: list[tuple[Path, str | None]] = []
        self.fail = fail

    def export_html(self, path: Path, *, title: str | None = None) -> Path:
        self.html_calls.append((Path(path), title))
        if self.fail:
            raise RuntimeError("boom")
        Path(path).write_text("<html>fake</html>")
        return Path(path)

    def screenshot(
        self,
        path: Path,
        *,
        scale: int | None = None,
        transparent_background: bool | None = None,
    ) -> Path:
        self.calls.append((Path(path), scale, transparent_background))
        if self.fail:
            raise RuntimeError("boom")
        Path(path).write_bytes(b"fake-png")
        return Path(path)


def _settings_with_dir(directory: Path) -> Settings:
    settings = Settings()
    settings.set("capture.directory", str(directory))
    return settings


def _menu(
    *,
    pid: int | None = 1,
    viewport: FakeViewport | None = None,
    main_pid: int | None = None,
    settings: Settings | None = None,
    log=None,
) -> ExportMenu:
    from PySide6.QtWidgets import QWidget

    window = QWidget()
    return ExportMenu(
        window,
        current_plotter_id=lambda: pid,
        viewport_for_plotter=lambda _pid: viewport,
        main_plotter_id=lambda: main_pid,
        settings=settings,
        log=log,
    )


class TestMenuShape:
    def test_menu_title_and_actions(self, offscreen_qapp):
        menu = _menu(viewport=FakeViewport())
        assert menu.title() == "Export"
        labels = [a.text() for a in menu.actions() if not a.isSeparator()]
        assert labels == [
            "Screenshot",
            "Screenshot As…",
            "Save as HTML…",
            "Animate…",
            "Media Folder",
        ]
        capture_action = next(
            a for a in menu.actions() if a.text() == "Screenshot"
        )
        assert not capture_action.shortcut().isEmpty()
        animate_action = next(a for a in menu.actions() if a.text() == "Animate…")
        assert not animate_action.shortcut().isEmpty()


class TestCaptureViewport:
    def test_capture_writes_file_with_settings_kwargs_and_logs(
        self, offscreen_qapp, tmp_path
    ):
        settings = _settings_with_dir(tmp_path)
        settings.set("capture.scale", 2)
        settings.set("capture.transparent", "yes")
        viewport = FakeViewport()
        logs: list[tuple[str, str, bool]] = []
        menu = _menu(
            viewport=viewport, settings=settings, log=lambda *a: logs.append(a)
        )

        path = menu.capture_viewport()

        assert path is not None
        assert path.exists()
        assert path.parent == tmp_path
        assert viewport.calls == [(path, 2, True)]
        assert logs == [("capture", f"saved {path}", True)]

    def test_falls_back_to_main_plotter(self, offscreen_qapp, tmp_path):
        settings = _settings_with_dir(tmp_path)
        viewport = FakeViewport()
        menu = _menu(pid=None, viewport=viewport, main_pid=7, settings=settings)

        pid, resolved = menu.resolve_viewport()

        assert pid == 7
        assert resolved is viewport

    def test_no_viewport_logs_error(self, offscreen_qapp):
        logs: list[tuple[str, str, bool]] = []
        no_plotter = _menu(
            pid=None, viewport=None, main_pid=None, log=lambda *a: logs.append(a)
        )
        assert no_plotter.capture_viewport() is None
        assert logs == [("capture", "no Plotter to capture", False)]

        logs.clear()
        dead_viewport = _menu(pid=3, viewport=None, log=lambda *a: logs.append(a))
        assert dead_viewport.capture_viewport() is None
        assert logs == [("capture", "Plotter 3 has no live viewport", False)]

    def test_screenshot_exception_logs_error(self, offscreen_qapp, tmp_path):
        settings = _settings_with_dir(tmp_path)
        viewport = FakeViewport(fail=True)
        logs: list[tuple[str, str, bool]] = []
        menu = _menu(
            viewport=viewport, settings=settings, log=lambda *a: logs.append(a)
        )

        result = menu.capture_viewport()

        assert result is None
        assert logs == [("capture", "screenshot failed: boom", False)]

    def test_unwritable_directory_logs_error(self, offscreen_qapp, tmp_path):
        blocker = tmp_path / "blocker"
        blocker.write_text("x")
        bad_dir = blocker / "sub"  # cannot mkdir under a plain file
        settings = _settings_with_dir(bad_dir)
        logs: list[tuple[str, str, bool]] = []
        menu = _menu(
            viewport=FakeViewport(), settings=settings, log=lambda *a: logs.append(a)
        )

        result = menu.capture_viewport()

        assert result is None
        assert len(logs) == 1
        source, message, ok = logs[0]
        assert source == "capture"
        assert ok is False
        assert "cannot create" in message


class TestCaptureViewportAs:
    def test_capture_as_uses_dialog_path_and_cancel_is_silent(
        self, offscreen_qapp, tmp_path, monkeypatch
    ):
        from _pva.views import capture_ui as capture_ui_mod

        settings = _settings_with_dir(tmp_path)
        viewport = FakeViewport()
        logs: list[tuple[str, str, bool]] = []
        menu = _menu(
            viewport=viewport, settings=settings, log=lambda *a: logs.append(a)
        )

        seen_start_paths: list[str] = []
        chosen = tmp_path / "chosen.png"

        def fake_get_save_file_name(parent, caption, start_path, filter_str):
            seen_start_paths.append(start_path)
            return str(chosen), filter_str

        monkeypatch.setattr(
            capture_ui_mod.QFileDialog, "getSaveFileName", fake_get_save_file_name
        )

        result = menu.capture_viewport_as()

        assert result == chosen
        assert chosen.exists()
        assert seen_start_paths and seen_start_paths[0].startswith(str(tmp_path))

        # Cancel (empty path): silent -- no log line, no write.
        monkeypatch.setattr(
            capture_ui_mod.QFileDialog,
            "getSaveFileName",
            lambda *a, **k: ("", ""),
        )
        logs.clear()
        canceled = menu.capture_viewport_as()
        assert canceled is None
        assert logs == []

    def test_capture_as_missing_viewport_never_opens_dialog(
        self, offscreen_qapp, monkeypatch
    ):
        from _pva.views import capture_ui as capture_ui_mod

        logs: list[tuple[str, str, bool]] = []
        menu = _menu(
            pid=None, viewport=None, main_pid=None, log=lambda *a: logs.append(a)
        )

        def fail_if_called(*_a, **_k):
            pytest.fail("dialog must not open with no resolvable viewport")

        monkeypatch.setattr(
            capture_ui_mod.QFileDialog, "getSaveFileName", fail_if_called
        )

        assert menu.capture_viewport_as() is None
        assert logs == [("capture", "no Plotter to capture", False)]


class TestOpenScreenshotsFolder:
    def test_open_folder_creates_dir_and_opens_url(
        self, offscreen_qapp, tmp_path, monkeypatch
    ):
        from _pva.views import capture_ui as capture_ui_mod

        target = tmp_path / "shots"
        settings = _settings_with_dir(target)
        opened: list[str] = []
        monkeypatch.setattr(
            capture_ui_mod.QDesktopServices,
            "openUrl",
            lambda url: opened.append(url.toLocalFile()),
        )
        menu = _menu(viewport=FakeViewport(), settings=settings)

        menu.open_screenshots_folder()

        assert target.is_dir()
        assert opened == [str(target)]


class TestAnimateEditorLifecycle:
    def _menu_with_animate(self, *, pid: int | None = 1):
        from PySide6.QtWidgets import QWidget

        from _pva.base.graph import Graph
        from _pva.base.nodes.plotter import XYZPlotterNode
        from _pva.controllers.animate import AnimateController
        from _pva.models.graph import GraphModel

        graph = Graph()
        ptid = graph.add_node(XYZPlotterNode())
        graph.main_plotter_id = ptid
        model = GraphModel(graph)
        model.subscribe()

        class FakeDispatch:
            def request_pass(self):
                pass

            def evaluate_many(self, ids):
                pass

        animate = AnimateController(
            model,
            dispatch=FakeDispatch(),
            viewport_for_plotter=lambda _pid: None,
            spawn=lambda: None,
        )
        window = QWidget()
        menu = ExportMenu(
            window,
            current_plotter_id=lambda: pid,
            viewport_for_plotter=lambda _pid: None,
            main_plotter_id=lambda: ptid,
            animate=animate,
            graph_model=lambda: model,
        )
        return menu, model

    def test_open_animate_editor_returns_one_live_instance(self, offscreen_qapp):
        menu, _model = self._menu_with_animate()

        first = menu.open_animate_editor()
        second = menu.open_animate_editor()

        assert first is not None
        assert first is second

    def test_no_animate_controller_logs_and_returns_none(self, offscreen_qapp):
        logs: list[tuple[str, str, bool]] = []
        menu = _menu(viewport=FakeViewport(), log=lambda *a: logs.append(a))

        assert menu.open_animate_editor() is None
        assert logs == [("capture", "no Animate controller wired", False)]


class TestForWindow:
    def test_for_window_resolves_combo_and_fallback(self, offscreen_qapp):
        import types

        viewport = FakeViewport()

        class FakeCombo:
            def __init__(self, data):
                self._data = data

            def currentData(self):
                return self._data

        class FakeGraph:
            main_plotter_id = 7

        class FakeGraphModel:
            base = FakeGraph()

        class FakeViewportCtrl:
            def viewport_for_plotter(self, pid):
                return viewport if pid == 7 else None

        class FakeCore:
            graph_model = FakeGraphModel()
            viewport_ctrl = FakeViewportCtrl()
            animate = None

        class FakeCameraTab:
            plotter_combo = FakeCombo(None)  # nothing selected -> fallback

        window = types.SimpleNamespace(
            camera_tab=FakeCameraTab(), core=FakeCore(), _log=lambda *a: None
        )

        menu = ExportMenu.for_window(window)
        pid, resolved = menu.resolve_viewport()

        assert pid == 7
        assert resolved is viewport


class TestCameraViewsForwarding:
    def test_for_window_passes_the_windows_store(self, offscreen_qapp):
        import types

        from _pva.base.camera_views import CameraViews

        store = CameraViews(autosave=False)

        class FakeCombo:
            @staticmethod
            def currentData():
                return None

        window = types.SimpleNamespace(
            camera_tab=types.SimpleNamespace(plotter_combo=FakeCombo()),
            core=types.SimpleNamespace(
                graph_model=types.SimpleNamespace(
                    base=types.SimpleNamespace(main_plotter_id=None)
                ),
                viewport_ctrl=types.SimpleNamespace(
                    viewport_for_plotter=lambda pid: None
                ),
                animate=None,
            ),
            _log=lambda *a: None,
            camera_views=store,
        )
        assert ExportMenu.for_window(window)._camera_views is store

    def test_a_window_without_a_store_gives_none(self, offscreen_qapp):
        import types

        class FakeCombo:
            @staticmethod
            def currentData():
                return None

        window = types.SimpleNamespace(
            camera_tab=types.SimpleNamespace(plotter_combo=FakeCombo()),
            core=types.SimpleNamespace(
                graph_model=types.SimpleNamespace(
                    base=types.SimpleNamespace(main_plotter_id=None)
                ),
                viewport_ctrl=types.SimpleNamespace(
                    viewport_for_plotter=lambda pid: None
                ),
                animate=None,
            ),
            _log=lambda *a: None,
        )
        assert ExportMenu.for_window(window)._camera_views is None


class TestSaveHtmlAs:
    def test_dialog_path_written_with_html_default_and_logged(
        self, offscreen_qapp, tmp_path, monkeypatch
    ):
        from _pva.views import capture_ui as capture_ui_mod

        settings = _settings_with_dir(tmp_path)
        viewport = FakeViewport()
        logs: list[tuple[str, str, bool]] = []
        menu = _menu(
            viewport=viewport, settings=settings, log=lambda *a: logs.append(a)
        )
        seen: list[tuple[str, str, str]] = []
        chosen = tmp_path / "scene.html"

        def fake_get_save_file_name(parent, caption, start_path, filter_str):
            seen.append((caption, start_path, filter_str))
            return str(chosen), filter_str

        monkeypatch.setattr(
            capture_ui_mod.QFileDialog, "getSaveFileName", fake_get_save_file_name
        )

        result = menu.save_html_as()

        assert result == chosen
        assert chosen.exists()
        # No graph wired in: an untitled page.
        assert viewport.html_calls == [(chosen, None)]
        caption, start_path, filter_str = seen[0]
        assert caption == "Save as HTML"
        assert start_path.startswith(str(tmp_path))
        assert start_path.endswith(".html")
        assert "*.html" in filter_str
        assert logs == [("capture", f"saved {chosen}", True)]

    def test_cancel_is_silent(self, offscreen_qapp, tmp_path, monkeypatch):
        from _pva.views import capture_ui as capture_ui_mod

        viewport = FakeViewport()
        logs: list[tuple[str, str, bool]] = []
        menu = _menu(
            viewport=viewport,
            settings=_settings_with_dir(tmp_path),
            log=lambda *a: logs.append(a),
        )
        monkeypatch.setattr(
            capture_ui_mod.QFileDialog, "getSaveFileName", lambda *a, **k: ("", "")
        )

        assert menu.save_html_as() is None
        assert logs == []
        assert viewport.html_calls == []

    def test_missing_viewport_never_opens_dialog(self, offscreen_qapp, monkeypatch):
        from _pva.views import capture_ui as capture_ui_mod

        logs: list[tuple[str, str, bool]] = []
        menu = _menu(
            pid=None, viewport=None, main_pid=None, log=lambda *a: logs.append(a)
        )

        def fail_if_called(*_a, **_k):
            pytest.fail("dialog must not open with no resolvable viewport")

        monkeypatch.setattr(
            capture_ui_mod.QFileDialog, "getSaveFileName", fail_if_called
        )

        assert menu.save_html_as() is None
        assert logs == [("capture", "no Plotter to export", False)]

    def test_failed_export_logs_and_returns_none(
        self, offscreen_qapp, tmp_path, monkeypatch
    ):
        from _pva.views import capture_ui as capture_ui_mod

        viewport = FakeViewport(fail=True)
        logs: list[tuple[str, str, bool]] = []
        menu = _menu(
            viewport=viewport,
            settings=_settings_with_dir(tmp_path),
            log=lambda *a: logs.append(a),
        )
        chosen = tmp_path / "scene.html"
        monkeypatch.setattr(
            capture_ui_mod.QFileDialog,
            "getSaveFileName",
            lambda *a, **k: (str(chosen), ""),
        )

        assert menu.save_html_as() is None
        assert not chosen.exists()
        assert logs == [("capture", "HTML export failed: boom", False)]

    def test_page_title_is_the_plotter_node_title(
        self, offscreen_qapp, tmp_path, monkeypatch
    ):
        from PySide6.QtWidgets import QWidget

        from _pva.views import capture_ui as capture_ui_mod

        class _Node:
            title = "Main Plotter"

        class _Base:
            def node(self, pid):
                assert pid == 1
                return _Node()

        class _Graph:
            base = _Base()

        viewport = FakeViewport()
        menu = ExportMenu(
            QWidget(),
            current_plotter_id=lambda: 1,
            viewport_for_plotter=lambda _pid: viewport,
            main_plotter_id=lambda: None,
            settings=_settings_with_dir(tmp_path),
            graph_model=_Graph,
        )
        chosen = tmp_path / "scene.html"
        monkeypatch.setattr(
            capture_ui_mod.QFileDialog,
            "getSaveFileName",
            lambda *a, **k: (str(chosen), ""),
        )

        assert menu.save_html_as() == chosen
        assert viewport.html_calls == [(chosen, "Main Plotter")]
