"""Tests for controllers/animate.py: AnimateController (SCHEMA,
"Animations").

Headless by construction, like ``test_macro_controller.py``: no real
``QApplication`` is constructed anywhere -- ``GraphModel`` is a plain
``QObject`` subclass (safe to build without one, same precedent), and
the injected ``spawn`` seam returns a plain Python double with
hand-rolled "signals" (``.connect``/``.emit``) rather than a real
``QProcess``, so these tests never touch Qt's process/event-loop
machinery at all.  Deliberately does *not* use the ``offscreen_qapp``
fixture: this module (via ``controllers/animate.py`` ->
``base/plot3d.py``) pulls in pyvista transitively, and
``conftest.py``'s own ``offscreen_qapp`` docstring calls out
``controllers/*`` as exactly the case that fixture is not safe for
(the dual-Qt segfault its gated ``qapp`` fixture exists to guard
against) -- staying fixture-free sidesteps the question entirely.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from _pva.base.animation import Driver
from _pva.base.graph import Graph
from _pva.base.nodes.leaves import PlotNode
from _pva.base.nodes.plotter import XYZPlotterNode
from _pva.base.nodes.shapes import SphereNode
from _pva.base.settings import Settings, _SettingsSingleton
from _pva.controllers.animate import AnimateController
from _pva.models.graph import GraphModel
from _pva.models.terminal import TerminalModel


@pytest.fixture(autouse=True)
def _settings_singleton(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A throwaway process-wide Settings singleton (``capture.jobs``
    etc.), reset after each test."""
    monkeypatch.setattr(
        _SettingsSingleton, "instance", Settings(path=tmp_path / "s.yaml")
    )


class FakeSignal:
    """A hand-rolled Qt-signal stand-in: one slot, ``connect``/``emit``."""

    def __init__(self) -> None:
        self._slot = None

    def connect(self, slot) -> None:
        self._slot = slot

    def emit(self, *args: object) -> None:
        if self._slot is not None:
            self._slot(*args)


class FakeProcess:
    """A ``QProcess``-shaped double: records ``start`` and lets the
    test drive stdout/finish deterministically."""

    def __init__(self) -> None:
        self.readyReadStandardOutput = FakeSignal()
        self.finished = FakeSignal()
        self.errorOccurred = FakeSignal()
        self.started_with: tuple[str, list[str]] | None = None
        self.terminated = False
        self.killed = False
        self._stdout = b""

    def start(self, program: str, arguments: list[str]) -> None:
        self.started_with = (program, list(arguments))

    def readAllStandardOutput(self) -> bytes:
        data, self._stdout = self._stdout, b""
        return data

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True

    # -- test driving helpers -----------------------------------------------

    def fail_to_start(self) -> None:
        from PySide6.QtCore import QProcess

        self.errorOccurred.emit(QProcess.ProcessError.FailedToStart)

    def feed_stdout(self, text: str) -> None:
        self._stdout += text.encode("utf-8")
        self.readyReadStandardOutput.emit()

    def finish(self, exit_code: int) -> None:
        self.finished.emit(exit_code, 0)


class FakeCamera:
    def __init__(self) -> None:
        self.position = (1.0, 2.0, 3.0)
        self.focal_point = (0.0, 0.0, 0.0)
        self.up = (0.0, 0.0, 1.0)
        self.view_angle = 30.0
        self.parallel_projection = False


class FakePlotter:
    def __init__(self) -> None:
        self.camera = FakeCamera()


class FakeViewport:
    def __init__(self) -> None:
        self.plotter = FakePlotter()


class FakeDispatch:
    def __init__(self) -> None:
        self.request_pass_calls = 0
        self.evaluate_many_calls: list[list[int]] = []

    def request_pass(self) -> None:
        self.request_pass_calls += 1

    def evaluate_many(self, ids) -> None:
        self.evaluate_many_calls.append(list(ids))


class FakeHistory:
    def __init__(self) -> None:
        self.records: list[tuple[str, object]] = []

    def record(self, label: str, *, key: object = None) -> None:
        self.records.append((label, key))


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def _build() -> tuple[Graph, GraphModel, TerminalModel, int, int, int]:
    graph = Graph()
    model = GraphModel(graph)
    model.subscribe()
    terminal = TerminalModel()
    sid = graph.add_node(SphereNode())
    pid = graph.add_node(PlotNode())
    ptid = graph.add_node(XYZPlotterNode())
    graph.connect(sid, pid, "in")
    graph.connect(pid, ptid, "scene")
    graph.main_plotter_id = ptid
    return graph, model, terminal, sid, pid, ptid


def _add_animation(graph: Graph, sid: int, *, name: str = "orbit") -> int:
    driver = Driver(
        node_id=sid,
        param="radius",
        component=None,
        mode="range",
        start=1.0,
        stop=2.5,
        steps=4,
        values=(),
    )
    anim = graph.add_animation(name, None, [driver])
    return anim.id


def _controller(
    model: GraphModel,
    terminal: TerminalModel,
    *,
    dispatch: FakeDispatch | None = None,
    viewport: FakeViewport | None = None,
    history: FakeHistory | None = None,
    process: FakeProcess | None = None,
    camera_views=None,
) -> tuple[AnimateController, FakeDispatch, FakeProcess]:
    dispatch = dispatch if dispatch is not None else FakeDispatch()
    viewport = viewport if viewport is not None else FakeViewport()
    process = process if process is not None else FakeProcess()
    controller = AnimateController(
        model,
        dispatch=dispatch,
        viewport_for_plotter=lambda pid: viewport,
        terminal_model=terminal,
        history=history,
        spawn=lambda: process,
        camera_views=camera_views,
    )
    return controller, dispatch, process


# ---------------------------------------------------------------------------
# apply_frame
# ---------------------------------------------------------------------------


class TestApplyFrame:
    def test_sets_the_swept_parameter(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, dispatch, _process = _controller(model, terminal)

        assert controller.apply_frame(anim_id, 2) is True
        assert graph.node(sid).params["radius"].value == pytest.approx(2.0)
        assert dispatch.request_pass_calls == 1

    def test_records_history_once_per_animation(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        history = FakeHistory()
        controller, _dispatch, _process = _controller(model, terminal, history=history)

        controller.apply_frame(anim_id, 0)
        controller.apply_frame(anim_id, 1)
        assert history.records == [("Animate preview", ("animate", anim_id))] * 2

    def test_unknown_animation_is_a_guarded_failure(self):
        graph, model, terminal, sid, pid, ptid = _build()
        controller, dispatch, _process = _controller(model, terminal)

        assert controller.apply_frame(999, 0) is False
        assert dispatch.request_pass_calls == 0
        assert terminal.records()  # a guarded failure logged

    def test_out_of_range_index_is_a_guarded_failure(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, dispatch, _process = _controller(model, terminal)

        assert controller.apply_frame(anim_id, 99) is False
        assert dispatch.request_pass_calls == 0

    def test_demands_parameter_driven_camera_roots(self):
        from _pva.base.nodes.leaves import CameraNode

        graph, model, terminal, sid, pid, ptid = _build()
        cid = graph.add_node(CameraNode())
        graph.connect(cid, ptid, "scene")
        anim_id = _add_animation(graph, sid)
        controller, dispatch, _process = _controller(model, terminal)

        assert controller.apply_frame(anim_id, 1) is True
        assert dispatch.evaluate_many_calls == [[cid]]

    def test_zero_drivers_is_a_guarded_failure(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = graph.add_animation("empty", None, []).id
        controller, dispatch, _process = _controller(model, terminal)

        assert controller.apply_frame(anim_id, 0) is False
        assert dispatch.request_pass_calls == 0
        records = terminal.records()
        assert any("no drivers" in r.message for r in records)


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------


class TestRender:
    def test_writes_a_temp_session_carrying_the_captured_pose(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, _dispatch, process = _controller(model, terminal)

        assert controller.render(anim_id) is True
        assert process.started_with is not None
        program, args = process.started_with
        assert "--headless" in args
        session_path = Path(args[args.index("--headless") + 1])
        assert session_path.exists()

        from _pva.base.session import load_session

        reloaded = load_session(session_path)
        saved_anim = reloaded.animation_named("orbit")
        assert saved_anim is not None
        assert saved_anim.camera == {
            "position": [1.0, 2.0, 3.0],
            "focal": [0.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "view_angle": 30.0,
            "parallel": False,
        }
        controller.cancel()  # avoid leaving the FakeProcess "running"

    def _saved_camera(self, process: FakeProcess) -> dict:
        from _pva.base.session import load_session

        _program, args = process.started_with
        reloaded = load_session(Path(args[args.index("--headless") + 1]))
        return reloaded.animation_named("orbit")

    def _store(self):
        from _pva.base.camera_views import CameraView, CameraViews

        pose = {
            "position": [9.0, 8.0, 7.0],
            "focal": [0.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "view_angle": 25.0,
            "parallel": False,
        }
        return CameraViews([CameraView("Wide", pose, "explicit", False, None)], autosave=False)

    def test_camera_view_resolves_through_the_store(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        graph.update_animation(anim_id, camera_view="Wide")
        controller, _dispatch, process = _controller(
            model, terminal, camera_views=self._store()
        )

        assert controller.render(anim_id) is True
        saved = self._saved_camera(process)
        assert saved.camera["position"] == [9.0, 8.0, 7.0]
        assert saved.camera_view == "Wide"
        controller.cancel()

    def test_resolved_view_renders_without_a_live_viewport(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        graph.update_animation(anim_id, camera_view="Wide")
        process = FakeProcess()
        controller = AnimateController(
            model,
            dispatch=FakeDispatch(),
            viewport_for_plotter=lambda pid: None,
            terminal_model=terminal,
            spawn=lambda: process,
            camera_views=self._store(),
        )

        assert controller.render(anim_id) is True
        assert self._saved_camera(process).camera["position"] == [9.0, 8.0, 7.0]
        controller.cancel()

    def test_missing_view_falls_back_to_live_with_a_warning(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        graph.update_animation(anim_id, camera_view="Gone")
        controller, _dispatch, process = _controller(
            model, terminal, camera_views=self._store()
        )

        assert controller.render(anim_id) is True
        saved = self._saved_camera(process)
        assert saved.camera["position"] == [1.0, 2.0, 3.0]
        assert saved.camera_view == "Gone"
        warnings_ = [r for r in terminal.records() if r.severity == "warning"]
        assert any("'Gone' not found" in r.message for r in warnings_)
        controller.cancel()

    def test_launch_argv_names_the_animation_and_jobs(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, _dispatch, process = _controller(model, terminal)

        controller.render(anim_id)
        _program, args = process.started_with
        assert "--animate" in args
        assert args[args.index("--animate") + 1] == "orbit"
        assert "--jobs" in args

    def test_refuses_a_second_render_while_running(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, _dispatch, process = _controller(model, terminal)

        assert controller.render(anim_id) is True
        assert controller.running is True
        assert controller.render(anim_id) is False

    def test_forwards_progress_lines(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, _dispatch, process = _controller(model, terminal)
        progress: list[tuple[int, int]] = []
        controller.on_progress = lambda done, total: progress.append((done, total))

        controller.render(anim_id)
        process.feed_stdout("PVA_PROGRESS 1 4\nPVA_PROGRESS 2 4\n")
        assert progress == [(1, 4), (2, 4)]

    def test_logs_done_and_error_lines(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, _dispatch, process = _controller(model, terminal)

        controller.render(anim_id)
        process.feed_stdout("PVA_ERROR node 3: boom\nPVA_DONE /tmp/out.mp4\n")
        process.finish(0)
        records = terminal.records()
        messages = [r.message for r in records]
        assert any("/tmp/out.mp4" in m for m in messages)
        assert any("boom" in m for m in messages)
        severities = {r.message: r.severity for r in records}
        assert severities["node 3: boom"] == "error"
        assert severities["/tmp/out.mp4"] == "info"

    def test_logs_a_jobs_line_naming_the_worker_count(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, _dispatch, process = _controller(model, terminal)

        controller.render(anim_id)
        process.feed_stdout("PVA_JOBS 2 4096 12000\n")
        messages = [r.message for r in terminal.records()]
        assert any("2 render worker" in m for m in messages)

    def test_deletes_temp_session_and_data_dir_on_finish(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, _dispatch, process = _controller(model, terminal)

        controller.render(anim_id)
        _program, args = process.started_with
        session_path = Path(args[args.index("--headless") + 1])
        data_dir = session_path.with_name(f"{session_path.stem}.data")
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "node-1.npz").write_bytes(b"x")
        assert session_path.exists()

        finished: list[bool] = []
        controller.on_finished = finished.append
        process.finish(0)

        assert finished == [True]
        assert not session_path.exists()
        assert not data_dir.exists()
        assert not session_path.parent.exists()  # the whole scratch folder
        assert controller.running is False

    def test_session_snapshot_lives_in_a_tempfile_scratch_folder(self):
        import tempfile

        from _pva.base.paths import pva_home

        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, _dispatch, process = _controller(model, terminal)

        controller.render(anim_id)
        _program, args = process.started_with
        session_path = Path(args[args.index("--headless") + 1]).resolve()
        assert session_path.parent.name.startswith("pva-animate-")
        assert Path(tempfile.gettempdir()).resolve() in session_path.parents
        assert pva_home().resolve() not in session_path.parents
        controller.cancel()

    def test_pva_frames_line_logs_the_folder(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, _dispatch, process = _controller(model, terminal)

        controller.render(anim_id)
        process.feed_stdout("PVA_FRAMES /x\n")
        assert any(
            r.severity == "info" and "/x" in r.message for r in terminal.records()
        )
        controller.cancel()

    def test_on_finished_reports_false_for_nonzero_exit(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, _dispatch, process = _controller(model, terminal)
        controller.render(anim_id)

        finished: list[bool] = []
        controller.on_finished = finished.append
        process.finish(1)
        assert finished == [False]

    def test_unknown_animation_is_a_guarded_failure(self):
        graph, model, terminal, sid, pid, ptid = _build()
        controller, _dispatch, process = _controller(model, terminal)

        assert controller.render(999) is False
        assert process.started_with is None

    def test_no_viewport_is_a_guarded_failure(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller = AnimateController(
            model,
            dispatch=FakeDispatch(),
            viewport_for_plotter=lambda pid: None,
            terminal_model=terminal,
            spawn=FakeProcess,
        )

        assert controller.render(anim_id) is False

    def test_zero_drivers_is_a_guarded_failure(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = graph.add_animation("empty", None, []).id
        controller, _dispatch, process = _controller(model, terminal)

        assert controller.render(anim_id) is False
        assert process.started_with is None
        records = terminal.records()
        assert any("no drivers" in r.message for r in records)


# ---------------------------------------------------------------------------
# cancel / rebind_graph
# ---------------------------------------------------------------------------


class TestCancel:
    def test_terminates_the_running_process(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, _dispatch, process = _controller(model, terminal)
        controller.render(anim_id)

        controller.cancel()
        assert process.terminated is True

    def test_no_op_while_nothing_is_running(self):
        graph, model, terminal, sid, pid, ptid = _build()
        controller, _dispatch, _process = _controller(model, terminal)
        controller.cancel()  # must not raise

    def test_escalates_to_kill_when_the_child_ignores_terminate(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, _dispatch, process = _controller(model, terminal)
        deferred: list[tuple[int, object]] = []
        controller._defer = lambda ms, cb: deferred.append((ms, cb))
        controller.render(anim_id)

        controller.cancel()
        assert process.terminated is True
        assert process.killed is False
        assert len(deferred) == 1
        deferred[0][1]()  # the grace period elapses, the child is still running
        assert process.killed is True

    def test_does_not_kill_a_child_that_exited_in_time(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, _dispatch, process = _controller(model, terminal)
        deferred: list[tuple[int, object]] = []
        controller._defer = lambda ms, cb: deferred.append((ms, cb))
        controller.render(anim_id)

        controller.cancel()
        process.finish(130)
        deferred[0][1]()
        assert process.killed is False
        assert controller.running is False


class TestFailedToStart:
    def test_reports_a_failed_render_and_stops_running(self):
        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, _dispatch, process = _controller(model, terminal)
        finished: list[bool] = []
        controller.on_finished = finished.append
        controller.render(anim_id)
        assert controller.running is True

        process.fail_to_start()
        assert finished == [False]
        assert controller.running is False
        assert any("failed to start" in r.message for r in terminal.records())

    def test_other_errors_wait_for_finished(self):
        from PySide6.QtCore import QProcess

        graph, model, terminal, sid, pid, ptid = _build()
        anim_id = _add_animation(graph, sid)
        controller, _dispatch, process = _controller(model, terminal)
        finished: list[bool] = []
        controller.on_finished = finished.append
        controller.render(anim_id)

        process.errorOccurred.emit(QProcess.ProcessError.Crashed)
        assert finished == []
        assert controller.running is True
        process.finish(1)
        assert finished == [False]


class TestRebindGraph:
    def test_repoints_the_graph_model(self):
        graph, model, terminal, sid, pid, ptid = _build()
        controller, _dispatch, _process = _controller(model, terminal)

        fresh_graph = Graph()
        fresh_model = GraphModel(fresh_graph)
        fresh_model.subscribe()
        controller.rebind_graph(fresh_model)
        assert controller.graph_model is fresh_model
