"""Tests for views/session_ui.py: the File menu's file-system half.

Offscreen (the ungated ``offscreen_qapp`` fixture) and dialog-free:
every ``QFileDialog`` static and ``session_ui.ask_discard`` are
monkeypatched, so no real dialog ever blocks the test process.  A
:class:`FakeSession` stands in for :class:`~_pva.controllers.session.
SessionController` -- :class:`~_pva.views.session_ui.SessionFiles`
reaches it only through ``is_modified`` / ``current_path`` / ``save`` /
``load`` / ``new_session``, so the fake covers the whole contract
without wiring a real graph.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtWidgets import QFileDialog, QWidget

from _pva.base.paths import templates_dir
from _pva.base.recents import load_recents, push_recent
from _pva.views import session_ui
from _pva.views.menus import FileMenu
from _pva.views.session_ui import SessionFiles, window_title


class FakeSession:
    """A minimal stand-in for ``SessionController``."""

    def __init__(self) -> None:
        self.current_path: Path | None = None
        self._modified = False
        self.saved_paths: list[Path] = []
        self.loaded_paths: list[Path] = []
        self.loaded_untitled: list[bool] = []
        self.new_session_calls = 0
        self.fail_save = False
        self.fail_load = False
        self.template_saved_paths: list[Path] = []

    def is_modified(self) -> bool:
        return self._modified

    def save(self, path, *, as_copy=False):
        if self.fail_save:
            return None
        path = Path(path)
        if as_copy:
            self.template_saved_paths.append(path)
            return path
        self.saved_paths.append(path)
        self.current_path = path
        self._modified = False
        return path

    def load(self, path, *, untitled=False):
        if self.fail_load:
            return None
        path = Path(path)
        self.loaded_paths.append(path)
        self.loaded_untitled.append(untitled)
        if untitled:
            self.current_path = None
            self._modified = True
        else:
            self.current_path = path
            self._modified = False
        return (object(), None)

    def new_session(self):
        self.new_session_calls += 1
        self.current_path = None
        self._modified = False
        return object()


@pytest.fixture()
def window(offscreen_qapp) -> QWidget:
    return QWidget()


@pytest.fixture()
def session() -> FakeSession:
    return FakeSession()


@pytest.fixture()
def recents_file(tmp_path: Path) -> Path:
    return tmp_path / "recent.yaml"


@pytest.fixture()
def files(window: QWidget, session: FakeSession, recents_file: Path) -> SessionFiles:
    return SessionFiles(
        window,
        session,
        log=lambda source, message, ok: None,
        recents_path=recents_file,
    )


# ---------------------------------------------------------------------------
# window_title
# ---------------------------------------------------------------------------


class TestWindowTitle:
    def test_untitled_when_no_path(self):
        assert window_title(None) == "PVA — untitled"

    def test_shows_the_file_name(self):
        assert window_title(Path("/a/b/scene.pyv")) == "PVA — scene.pyv"

    def test_sonification_suffix(self):
        assert window_title(None, sonification=True) == "PVA — untitled · Sonification"
        assert (
            window_title(Path("/a/b/scene.pyv"), sonification=True)
            == "PVA — scene.pyv · Sonification"
        )
        assert window_title(None, sonification=False) == "PVA — untitled"


# ---------------------------------------------------------------------------
# Save / Save As
# ---------------------------------------------------------------------------


class TestSaveSession:
    def test_without_path_falls_through_to_save_as(
        self,
        files: SessionFiles,
        session: FakeSession,
        window: QWidget,
        recents_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        target = tmp_path / "new.pyv"
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), "")
        )
        written = files.save_session()
        assert written == target
        assert session.current_path == target
        assert window.windowTitle() == "PVA — new.pyv"
        assert str(target) in load_recents(recents_file)

    def test_with_path_skips_the_dialog(
        self,
        files: SessionFiles,
        session: FakeSession,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        session.current_path = tmp_path / "existing.pyv"
        called: list[bool] = []
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            lambda *a, **k: (called.append(True), ("", ""))[1],
        )
        written = files.save_session()
        assert written == tmp_path / "existing.pyv"
        assert called == []

    def test_save_as_cancelled_dialog_is_a_noop(
        self, files: SessionFiles, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
        assert files.save_session_as() is None


# ---------------------------------------------------------------------------
# Open / Open Recent
# ---------------------------------------------------------------------------


class TestOpenSession:
    def test_calls_before_replace_and_pushes_a_recent(
        self,
        files: SessionFiles,
        session: FakeSession,
        recents_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        target = tmp_path / "existing.pyv"
        target.write_text("x")
        monkeypatch.setattr(
            QFileDialog, "getOpenFileName", lambda *a, **k: (str(target), "")
        )
        calls: list[str] = []
        files.before_replace = lambda: calls.append("supersede")
        files.open_session()
        assert calls == ["supersede"]
        assert session.loaded_paths == [target]
        assert str(target) in load_recents(recents_file)

    def test_cancelled_dialog_is_a_noop(
        self,
        files: SessionFiles,
        session: FakeSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
        files.open_session()
        assert session.loaded_paths == []

    def test_open_recent_loads_directly_without_a_dialog(
        self, files: SessionFiles, session: FakeSession, tmp_path: Path
    ) -> None:
        target = tmp_path / "existing.pyv"
        target.write_text("x")
        files.open_recent(str(target))
        assert session.loaded_paths == [target]


# ---------------------------------------------------------------------------
# New from Template
# ---------------------------------------------------------------------------


class TestNewFromTemplate:
    def test_new_from_template_loads_untitled_and_keeps_recents(
        self,
        files: SessionFiles,
        session: FakeSession,
        recents_file: Path,
        tmp_path: Path,
    ) -> None:
        target = tmp_path / "empty-session.pyv"
        target.write_text("x")
        calls: list[str] = []
        files.before_replace = lambda: calls.append("supersede")
        files.new_from_template(str(target))
        assert calls == ["supersede"]
        assert session.loaded_paths == [target]
        assert session.loaded_untitled == [True]
        assert load_recents(recents_file) == []

    def test_new_from_template_honours_discard_prompt(
        self,
        files: SessionFiles,
        session: FakeSession,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        session._modified = True
        target = tmp_path / "empty-session.pyv"
        target.write_text("x")

        monkeypatch.setattr(session_ui, "ask_discard", lambda parent: "cancel")
        files.new_from_template(str(target))
        assert session.loaded_paths == []

        monkeypatch.setattr(session_ui, "ask_discard", lambda parent: "discard")
        files.new_from_template(str(target))
        assert session.loaded_paths == [target]

    def test_reload_without_a_file_loads_nothing(
        self, files: SessionFiles, session: FakeSession
    ) -> None:
        files.reload_session()
        assert session.loaded_paths == []

    def test_reload_unmodified_loads_the_current_path(
        self, files: SessionFiles, session: FakeSession, tmp_path: Path
    ) -> None:
        session.current_path = tmp_path / "a.pyv"
        files.reload_session()
        assert session.loaded_paths == [tmp_path / "a.pyv"]

    def test_reload_modified_prompts_unless_the_setting_is_off(
        self,
        files: SessionFiles,
        session: FakeSession,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        session.current_path = tmp_path / "a.pyv"
        session._modified = True
        monkeypatch.setattr(
            session_ui, "get_settings", lambda: {"editing.confirm_reload": True}
        )
        monkeypatch.setattr(session_ui, "ask_discard", lambda parent: "cancel")
        files.reload_session()
        assert session.loaded_paths == []
        monkeypatch.setattr(session_ui, "ask_discard", lambda parent: "discard")
        files.reload_session()
        assert session.loaded_paths == [tmp_path / "a.pyv"]

        session.loaded_paths.clear()
        session._modified = True
        monkeypatch.setattr(
            session_ui, "get_settings", lambda: {"editing.confirm_reload": False}
        )
        monkeypatch.setattr(
            session_ui, "ask_discard", lambda parent: pytest.fail("prompted")
        )
        files.reload_session()
        assert session.loaded_paths == [tmp_path / "a.pyv"]

    def test_new_from_template_failure_is_silent(
        self, files: SessionFiles, session: FakeSession, tmp_path: Path
    ) -> None:
        session.fail_load = True
        target = tmp_path / "empty-session.pyv"
        target.write_text("x")
        files.new_from_template(str(target))  # must not raise
        assert session.loaded_paths == []

    def test_connect_menu_wires_new_from_template(
        self,
        files: SessionFiles,
        session: FakeSession,
        tmp_path: Path,
        offscreen_qapp,
    ) -> None:
        menu = FileMenu()
        files.connect_menu(menu)
        target = tmp_path / "empty-session.pyv"
        target.write_text("x")
        menu.newFromTemplateRequested.emit(str(target))
        assert session.loaded_paths == [target]
        assert session.loaded_untitled == [True]


# ---------------------------------------------------------------------------
# Save as Template
# ---------------------------------------------------------------------------


class TestSaveProjectTemplate:
    def test_writes_under_templates_dir_and_lists_it(
        self,
        files: SessionFiles,
        session: FakeSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from PySide6.QtWidgets import QInputDialog

        from _pva.base.project_templates import user_project_templates

        monkeypatch.setattr(
            QInputDialog, "getText", staticmethod(lambda *a, **kw: ("My Template", True))
        )
        written = files.save_project_template()
        assert written == templates_dir() / "My Template.pyv"
        assert session.template_saved_paths == [written]
        # save() is a fake here (no real file on disk), so exercise the
        # discovery half against a real one instead.
        written.parent.mkdir(parents=True, exist_ok=True)
        written.write_text("x")
        assert "My Template" in user_project_templates().flat()

    def test_blank_name_is_a_noop(
        self,
        files: SessionFiles,
        session: FakeSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from PySide6.QtWidgets import QInputDialog

        monkeypatch.setattr(
            QInputDialog, "getText", staticmethod(lambda *a, **kw: ("   ", True))
        )
        assert files.save_project_template() is None
        assert session.template_saved_paths == []

    def test_cancelled_dialog_is_a_noop(
        self,
        files: SessionFiles,
        session: FakeSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from PySide6.QtWidgets import QInputDialog

        monkeypatch.setattr(
            QInputDialog, "getText", staticmethod(lambda *a, **kw: ("Name", False))
        )
        assert files.save_project_template() is None
        assert session.template_saved_paths == []

    def test_existing_template_asks_before_replacing(
        self,
        files: SessionFiles,
        session: FakeSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from PySide6.QtWidgets import QInputDialog

        from _pva.views import menus

        existing = templates_dir() / "Taken.pyv"
        existing.parent.mkdir(parents=True, exist_ok=True)
        existing.write_text("x")
        asked: list[tuple[Path, str]] = []

        def fake_confirm(parent, path, what):
            asked.append((path, what))
            return False

        monkeypatch.setattr(menus, "confirm_replace", fake_confirm)
        answers = [("Taken", True), ("Taken 2", True)]
        monkeypatch.setattr(
            QInputDialog, "getText", staticmethod(lambda *a, **kw: answers.pop(0))
        )
        written = files.save_project_template()
        assert asked == [(existing, "template")]
        assert written == templates_dir() / "Taken 2.pyv"
        assert session.template_saved_paths == [written]

    def test_connect_menu_wires_save_template(
        self,
        files: SessionFiles,
        session: FakeSession,
        offscreen_qapp,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from PySide6.QtWidgets import QInputDialog

        monkeypatch.setattr(
            QInputDialog, "getText", staticmethod(lambda *a, **kw: ("Name", True))
        )
        menu = FileMenu()
        files.connect_menu(menu)
        menu.saveTemplateRequested.emit()
        assert session.template_saved_paths == [templates_dir() / "Name.pyv"]


# ---------------------------------------------------------------------------
# Clear Recent
# ---------------------------------------------------------------------------


class TestClearRecent:
    def test_empties_the_persisted_list(
        self, files: SessionFiles, recents_file: Path
    ) -> None:
        push_recent("a.pyv", recents_file)
        assert load_recents(recents_file) != []
        files.clear_recents()
        assert load_recents(recents_file) == []


# ---------------------------------------------------------------------------
# New Session
# ---------------------------------------------------------------------------


class TestNewSession:
    def test_clears_title(
        self, files: SessionFiles, session: FakeSession, window: QWidget
    ) -> None:
        session.current_path = Path("/a/scene.pyv")
        files.new_session()
        assert session.new_session_calls == 1
        assert window.windowTitle() == "PVA — untitled"


# ---------------------------------------------------------------------------
# Unsaved-changes prompt
# ---------------------------------------------------------------------------


class TestUnsavedPrompt:
    def test_not_shown_when_clean(
        self,
        files: SessionFiles,
        session: FakeSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        session._modified = False
        called: list[bool] = []
        monkeypatch.setattr(
            session_ui, "ask_discard", lambda parent: called.append(True)
        )
        assert files._confirm_discard() is True
        assert called == []

    def test_cancel_aborts(
        self,
        files: SessionFiles,
        session: FakeSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        session._modified = True
        monkeypatch.setattr(session_ui, "ask_discard", lambda parent: "cancel")
        assert files._confirm_discard() is False

    def test_discard_proceeds(
        self,
        files: SessionFiles,
        session: FakeSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        session._modified = True
        monkeypatch.setattr(session_ui, "ask_discard", lambda parent: "discard")
        assert files._confirm_discard() is True

    def test_save_saves_then_proceeds(
        self,
        files: SessionFiles,
        session: FakeSession,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        session._modified = True
        session.current_path = tmp_path / "scene.pyv"
        monkeypatch.setattr(session_ui, "ask_discard", lambda parent: "save")
        assert files._confirm_discard() is True
        assert session.saved_paths == [tmp_path / "scene.pyv"]

    def test_failed_save_aborts(
        self,
        files: SessionFiles,
        session: FakeSession,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        session._modified = True
        session.current_path = tmp_path / "scene.pyv"
        session.fail_save = True
        monkeypatch.setattr(session_ui, "ask_discard", lambda parent: "save")
        assert files._confirm_discard() is False

    def test_new_session_prompts_and_respects_cancel(
        self,
        files: SessionFiles,
        session: FakeSession,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        session._modified = True
        monkeypatch.setattr(session_ui, "ask_discard", lambda parent: "cancel")
        files.new_session()
        assert session.new_session_calls == 0

    def test_open_session_prompts_and_respects_discard(
        self,
        files: SessionFiles,
        session: FakeSession,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        session._modified = True
        target = tmp_path / "existing.pyv"
        target.write_text("x")
        monkeypatch.setattr(
            QFileDialog, "getOpenFileName", lambda *a, **k: (str(target), "")
        )
        monkeypatch.setattr(session_ui, "ask_discard", lambda parent: "discard")
        files.open_session()
        assert session.loaded_paths == [target]


# ---------------------------------------------------------------------------
# Settings dialog lifecycle
# ---------------------------------------------------------------------------


class TestOpenAbout:
    def test_open_about_single_instance(
        self, files: SessionFiles, offscreen_qapp
    ) -> None:
        files.open_about()
        first = files._about_dialog
        assert first is not None
        files.open_about()
        assert files._about_dialog is first
        first.close()
        offscreen_qapp.processEvents()
        assert files._about_dialog is None
        files.open_about()
        assert files._about_dialog is not None
        assert files._about_dialog is not first


class TestOpenSettings:
    def test_single_instance(self, files: SessionFiles) -> None:
        files.open_settings()
        first = files._settings_dialog
        assert first is not None
        files.open_settings()
        assert files._settings_dialog is first

    def test_rebuild_after_close(self, files: SessionFiles, offscreen_qapp) -> None:
        files.open_settings()
        first = files._settings_dialog
        first.close()
        offscreen_qapp.processEvents()  # WA_DeleteOnClose: force the deferred delete
        assert files._settings_dialog is None
        files.open_settings()
        assert files._settings_dialog is not None
        assert files._settings_dialog is not first

    def test_on_style_applied_reaches_the_window(
        self, files: SessionFiles, window: QWidget, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The dialog's ``on_style_applied`` hook is
        ``refresh_style(self._window)`` -- stub ``refresh_style`` here
        so this stays a unit test over the wiring, not style_refresh's
        own behavior (covered by test_style_refresh.py)."""
        calls: list[object] = []
        monkeypatch.setattr(session_ui, "refresh_style", calls.append)
        files.open_settings()
        files._settings_dialog._style_page._on_style_applied()
        assert calls == [window]

    def test_setting_applied_reaches_on_setting_applied(
        self, files: SessionFiles
    ) -> None:
        """The dialog's ``settingApplied`` signal reaches
        ``SessionFiles.on_setting_applied`` -- the assembly wires this
        to ``PaneDocks.on_setting_applied`` (``views/menubar.py``)."""
        calls: list[tuple[str, object]] = []
        files.on_setting_applied = lambda key, value: calls.append((key, value))
        files.open_settings()
        files._settings_dialog.settingApplied.emit("units.angle", "rad")
        assert calls == [("units.angle", "rad")]

    def test_setting_applied_is_a_no_op_with_no_hook_installed(
        self, files: SessionFiles
    ) -> None:
        files.open_settings()
        files._settings_dialog.settingApplied.emit("units.length", "km")  # no crash


# ---------------------------------------------------------------------------
# confirm_settings_close / shutdown (exit guard)
# ---------------------------------------------------------------------------


class _StubSettingsDialog:
    """A minimal stand-in for ``SettingsDialog`` -- ``SessionFiles``
    reaches it only through ``has_pending`` / ``confirm_close``.
    Records the ``notify`` kwarg each call is made with."""

    def __init__(self, *, pending: bool, confirm_result: bool = True) -> None:
        self._pending = pending
        self.confirm_result = confirm_result
        self.confirm_calls = 0
        self.notify_kwargs: list[bool] = []

    def has_pending(self) -> bool:
        return self._pending

    def confirm_close(self, *, notify: bool = True) -> bool:
        self.confirm_calls += 1
        self.notify_kwargs.append(notify)
        return self.confirm_result


class _StaleSettingsDialog:
    """Simulates a dialog whose underlying Qt C++ object is already
    gone (``destroyed`` has not fired on this side yet)."""

    def has_pending(self) -> bool:
        raise RuntimeError("Internal C++ object already deleted.")


class TestConfirmSettingsClose:
    def test_true_with_no_live_dialog(self, files: SessionFiles) -> None:
        assert files._settings_dialog is None
        assert files.confirm_settings_close() is True

    def test_true_when_dialog_has_nothing_pending(self, files: SessionFiles) -> None:
        dialog = _StubSettingsDialog(pending=False)
        files._settings_dialog = dialog
        assert files.confirm_settings_close() is True
        assert dialog.confirm_calls == 0  # never asked -- nothing pending

    def test_defers_to_dialog_confirm_close_when_pending(
        self, files: SessionFiles
    ) -> None:
        dialog = _StubSettingsDialog(pending=True, confirm_result=False)
        files._settings_dialog = dialog
        assert files.confirm_settings_close() is False
        assert dialog.confirm_calls == 1

    def test_defers_to_dialog_confirm_close_and_returns_true(
        self, files: SessionFiles
    ) -> None:
        dialog = _StubSettingsDialog(pending=True, confirm_result=True)
        files._settings_dialog = dialog
        assert files.confirm_settings_close() is True
        assert dialog.confirm_calls == 1

    def test_calls_confirm_close_with_notify_false(self, files: SessionFiles) -> None:
        """At app exit the restart notice must be skipped -- ``notify``
        is passed as ``False`` to the dialog's ``confirm_close``."""
        dialog = _StubSettingsDialog(pending=True, confirm_result=True)
        files._settings_dialog = dialog
        files.confirm_settings_close()
        assert dialog.notify_kwargs == [False]

    def test_stale_dialog_reference_is_treated_as_nothing_pending(
        self, files: SessionFiles
    ) -> None:
        files._settings_dialog = _StaleSettingsDialog()
        assert files.confirm_settings_close() is True


class TestShutdown:
    class _RecordingCore:
        def __init__(self) -> None:
            self.shutdown_calls = 0

        def shutdown(self) -> None:
            self.shutdown_calls += 1

    class _RecordingPlotter:
        def __init__(self, *, raises: bool = False) -> None:
            self.close_calls = 0
            self._raises = raises

        def close(self) -> None:
            self.close_calls += 1
            if self._raises:
                raise RuntimeError("boom")

    class _RecordingViewport:
        def __init__(self, *, raises: bool = False) -> None:
            self.plotter = TestShutdown._RecordingPlotter(raises=raises)

    def test_returns_false_and_skips_teardown_when_confirm_is_false(
        self, files: SessionFiles, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(files, "confirm_settings_close", lambda: False)
        core = self._RecordingCore()
        viewport = self._RecordingViewport()

        assert files.shutdown(core, viewport) is False
        assert core.shutdown_calls == 0
        assert viewport.plotter.close_calls == 0

    def test_runs_teardown_and_returns_true_when_confirmed(
        self, files: SessionFiles, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(files, "confirm_settings_close", lambda: True)
        core = self._RecordingCore()
        viewport = self._RecordingViewport()

        assert files.shutdown(core, viewport) is True
        assert core.shutdown_calls == 1
        assert viewport.plotter.close_calls == 1

    def test_plotter_close_errors_are_suppressed(
        self, files: SessionFiles, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(files, "confirm_settings_close", lambda: True)
        core = self._RecordingCore()
        viewport = self._RecordingViewport(raises=True)

        assert files.shutdown(core, viewport) is True
        assert core.shutdown_calls == 1

    def test_on_quit_runs_after_confirm_and_before_core_shutdown(
        self, files: SessionFiles, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(files, "confirm_settings_close", lambda: True)
        order: list[str] = []

        class _OrderRecordingCore(self._RecordingCore):
            def shutdown(self) -> None:
                order.append("core.shutdown")
                super().shutdown()

        core = _OrderRecordingCore()
        viewport = self._RecordingViewport()

        def on_quit() -> None:
            order.append("on_quit")

        assert files.shutdown(core, viewport, on_quit=on_quit) is True
        assert order == ["on_quit", "core.shutdown"]

    def test_on_quit_skipped_when_confirm_refuses(
        self, files: SessionFiles, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(files, "confirm_settings_close", lambda: False)
        core = self._RecordingCore()
        viewport = self._RecordingViewport()
        calls: list[bool] = []

        assert files.shutdown(core, viewport, on_quit=lambda: calls.append(True)) is False
        assert calls == []
        assert core.shutdown_calls == 0

    def test_on_quit_exceptions_are_suppressed(
        self, files: SessionFiles, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(files, "confirm_settings_close", lambda: True)
        core = self._RecordingCore()
        viewport = self._RecordingViewport()

        def on_quit() -> None:
            raise RuntimeError("boom")

        assert files.shutdown(core, viewport, on_quit=on_quit) is True
        assert core.shutdown_calls == 1

    def test_omitted_on_quit_still_works(
        self, files: SessionFiles, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(files, "confirm_settings_close", lambda: True)
        core = self._RecordingCore()
        viewport = self._RecordingViewport()

        assert files.shutdown(core, viewport) is True
        assert core.shutdown_calls == 1
