"""Tests for ``_pva/headless.py``: demand-root selection, per-frame
commit dispatch, and end-to-end screenshot/animate runs through the
real ``python -m _pva.run --headless`` CLI.

The end-to-end tests spawn a real subprocess (like
``test_run.py``'s import-hygiene test) with ``PVA_HOME`` pointed at a
fresh ``tmp_path`` and the real ffmpeg from the dev environment --
never a headed window (``QT_QPA_PLATFORM=offscreen``).
"""

from __future__ import annotations

import json
import multiprocessing
import os
import resource
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import psutil
import pytest
import yaml
from PIL import Image

from _pva.base.animation import Animation, Driver, animation_entry
from _pva.base.graph import Graph, PassResult
from _pva.base.errors import PvaError
from _pva.base.nodes.leaves import CameraNode, CsvExporterNode, PlotNode
from _pva.base.nodes.functions.stack_slice import StackSliceNode
from _pva.base.nodes.materializers import ReadNode
from _pva.base.nodes.plotter import XYZPlotterNode
from _pva.base.nodes.primitives import VectorNode
from _pva.base.nodes.readers import MASFileNode
from _pva.base.nodes.shapes import SphereNode
from _pva.base.plot3d import CameraPose
from _pva.base.render import CameraSpec, RenderSpec
from _pva.base.session import save_session
from _pva.cli import HeadlessArgs
from _pva.headless import (
    HeadlessScene,
    _worker_pool,
    export_roots,
    frame_footprint_bytes,
    render_roots,
    resolve_jobs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_headless_module_import_leaves_pyside6_out_of_sys_modules():
    """``_pva.headless`` never imports PySide6 -- a headless render
    process has no Qt event loop and must not pull one in."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import _pva.headless\n"
            "assert 'PySide6' not in sys.modules, sorted(sys.modules)\n",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# Graph builders
# ---------------------------------------------------------------------------


def _child_noop() -> None:
    pass


def _start_a_child_process(value: int) -> int:
    """Worker-side probe: start and join a child process (what a Tracer
    node does when it launches the mapfl tracer), then echo ``value``
    doubled so the caller can tell the work ran."""
    child = multiprocessing.get_context("spawn").Process(target=_child_noop)
    child.start()
    child.join()
    return value * 2


def _sigterm_handler_is_installed(_value: int) -> bool:
    handler = signal.getsignal(signal.SIGTERM)
    return handler not in (signal.SIG_DFL, signal.SIG_IGN, None)


class TestWorkerPool:
    def test_workers_may_start_child_processes(self):
        with _worker_pool(2) as pool:
            results = sorted(pool.imap_unordered(_start_a_child_process, [1, 2]))
        assert results == [2, 4]

    def test_workers_exit_through_sigterm_handler(self):
        with _worker_pool(1) as pool:
            assert pool.map(_sigterm_handler_is_installed, [0]) == [True]


# ---------------------------------------------------------------------------
# resolve_jobs / frame_footprint_bytes (memory-aware worker sizing)
# ---------------------------------------------------------------------------


class TestResolveJobs:
    def test_ceiling_from_setting(self):
        # A tiny footprint against plenty of available memory: the
        # configured ceiling alone decides.
        assert resolve_jobs(3, 10, footprint=1, available=10**12, cpu_count=8) == 3

    def test_ceiling_from_cpu_half_when_configured_zero(self):
        assert resolve_jobs(0, 10, footprint=0, available=10**12, cpu_count=8) == 4

    def test_memory_cap_wins_when_smaller(self):
        # 1 GiB available, default 0.8 headroom -> ~819 MiB budget; a
        # 300 MiB footprint fits 2 workers, under the 8-job ceiling.
        footprint = 300 * 1024 * 1024
        available = 1024 * 1024 * 1024
        assert (
            resolve_jobs(8, 10, footprint=footprint, available=available, cpu_count=16)
            == 2
        )

    def test_never_below_one(self):
        footprint = 100 * 1024 * 1024 * 1024  # 100 GiB: no worker fits
        available = 1024 * 1024 * 1024
        assert (
            resolve_jobs(8, 10, footprint=footprint, available=available, cpu_count=16)
            == 1
        )

    def test_capped_by_remaining_frames(self):
        assert resolve_jobs(8, 2, footprint=0, available=10**12, cpu_count=16) == 2

    def test_zero_footprint_falls_back_to_the_ceiling(self):
        assert resolve_jobs(5, 10, footprint=0, available=10**12, cpu_count=16) == 5


class TestFrameFootprint:
    def test_at_least_the_parent_rss(self):
        ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        parent_bytes = ru_maxrss if sys.platform == "darwin" else ru_maxrss * 1024
        assert frame_footprint_bytes() >= parent_bytes

    def test_includes_children_rss(self, monkeypatch: pytest.MonkeyPatch):
        import _pva.headless as headless_mod

        class FakeMemInfo:
            rss = 123_456_789

        class FakeChild:
            def memory_info(self):
                return FakeMemInfo()

        class FakeProcess:
            def children(self, recursive=True):
                return [FakeChild(), FakeChild()]

        monkeypatch.setattr(headless_mod.psutil, "Process", FakeProcess)
        assert frame_footprint_bytes() >= 2 * FakeMemInfo.rss

    def test_child_that_vanished_is_skipped(self, monkeypatch: pytest.MonkeyPatch):
        import _pva.headless as headless_mod

        class FakeMemInfo:
            rss = 42_000_000

        class LiveChild:
            def memory_info(self):
                return FakeMemInfo()

        class VanishedChild:
            def memory_info(self):
                raise psutil.NoSuchProcess(pid=999999)

        class FakeProcess:
            def children(self, recursive=True):
                return [LiveChild(), VanishedChild()]

        monkeypatch.setattr(headless_mod.psutil, "Process", FakeProcess)
        # Does not raise, and the vanished child contributes nothing.
        footprint = frame_footprint_bytes()
        assert footprint >= FakeMemInfo.rss


def _sphere_plot_graph() -> tuple[Graph, int, int, int]:
    """Sphere -> Plot -> XYZ Plotter, connected and visible -- no
    network/file dependency, cheap to evaluate."""
    graph = Graph()
    sid = graph.add_node(SphereNode())
    pid = graph.add_node(PlotNode())
    ptid = graph.add_node(XYZPlotterNode())
    graph.connect(sid, pid, "in")
    graph.connect(pid, ptid, "scene")
    graph.main_plotter_id = ptid
    return graph, sid, pid, ptid


class FakePlotter:
    def __init__(self) -> None:
        self.render_calls = 0

    def render(self) -> None:
        self.render_calls += 1


class FakeViewport:
    """Records every commit call -- ``HeadlessScene.render_frame``'s
    dispatch/skip logic tested without a real offscreen VTK plotter."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []
        self.plotter = FakePlotter()

    def execute_spec(self, spec: RenderSpec) -> None:
        self.calls.append(("execute_spec", spec.node_id))

    def apply_camera(self, spec: CameraSpec) -> None:
        self.calls.append(("apply_camera", spec.node_id))

    def remove_actor(self, node_id: int) -> None:
        self.calls.append(("remove_actor", node_id))

    def set_background(self, *args: object, **kwargs: object) -> None:
        pass

    def set_show_axes(self, *args: object, **kwargs: object) -> None:
        pass

    def set_show_sun(self, show: bool) -> None:
        # Only a truthy call is recorded: every scene's one-shot
        # apply_plotter_params also calls this with the node's
        # (usually False) default, and recording that call too would
        # spuriously appear in every other test's exact call list.
        if show:
            self.calls.append(("set_show_sun", int(show)))

    def set_grid_lines(self, spec: object) -> None:
        # Only a non-None spec is recorded, for the same reason as
        # set_show_sun above.
        if spec is not None:
            self.calls.append(("set_grid_lines", spec))

    def set_depth_peeling(self, *args: object, **kwargs: object) -> None:
        pass

    def _apply_letterbox(self, aspect: float | None) -> None:
        self.calls.append(("apply_letterbox", aspect))


# ---------------------------------------------------------------------------
# render_roots
# ---------------------------------------------------------------------------


class TestRenderRoots:
    def test_visible_plot_wired_to_target_is_included(self):
        graph, _sid, pid, ptid = _sphere_plot_graph()
        assert render_roots(graph, ptid) == [pid]

    def test_invisible_plot_is_excluded(self):
        graph, _sid, pid, ptid = _sphere_plot_graph()
        graph.node(pid).params.set("show", False)
        assert render_roots(graph, ptid) == []

    def test_plot_wired_to_a_different_plotter_is_excluded(self):
        graph, _sid, pid, ptid = _sphere_plot_graph()
        other = graph.add_node(XYZPlotterNode())
        assert render_roots(graph, other) == []
        assert render_roots(graph, ptid) == [pid]

    def test_unwired_plot_is_excluded(self):
        graph = Graph()
        graph.add_node(PlotNode())
        ptid = graph.add_node(XYZPlotterNode())
        assert render_roots(graph, ptid) == []

    def test_active_camera_needs_no_connected_producer(self):
        """Unlike EvaluationScheduler.demand_roots, a wired active
        Camera is a root even with nothing feeding its ports."""
        graph = Graph()
        cid = graph.add_node(CameraNode())
        ptid = graph.add_node(XYZPlotterNode())
        graph.node(cid).params.set("active", True)
        graph.connect(cid, ptid, "scene")
        assert render_roots(graph, ptid) == [cid]

    def test_inactive_camera_is_excluded(self):
        graph = Graph()
        cid = graph.add_node(CameraNode())
        ptid = graph.add_node(XYZPlotterNode())
        graph.connect(cid, ptid, "scene")
        assert render_roots(graph, ptid) == []

    def test_unwired_camera_is_excluded(self):
        graph = Graph()
        cid = graph.add_node(CameraNode())
        graph.node(cid).params.set("active", True)
        graph.add_node(XYZPlotterNode())
        assert render_roots(graph, 999) == []
        assert cid not in render_roots(graph, 999)


# ---------------------------------------------------------------------------
# export_roots and Auto Export during render_frame
# ---------------------------------------------------------------------------


def _auto_export_graph(folder: Path, *, auto: bool = True, wired: bool = True):
    """Sphere -> Plot -> Plotter plus Vector -> CSV Exporter writing
    ``folder/out.csv``; returns ``(graph, exporter_id, plotter_id)``."""
    graph, _sid, _pid, ptid = _sphere_plot_graph()
    vid = graph.add_node(VectorNode())
    eid = graph.add_node(CsvExporterNode())
    exporter = graph.node(eid)
    exporter.params.set("destination", "browse")
    exporter.params.set("directory", str(folder))
    exporter.params.set("filename", "out")
    exporter.params.set("auto", auto)
    if wired:
        graph.connect(vid, eid, "x")
    return graph, eid, ptid


class TestAutoExport:
    def test_export_roots_picks_auto_wired_exporters_only(self, tmp_path):
        graph, eid, _ptid = _auto_export_graph(tmp_path)
        assert export_roots(graph) == [eid]
        graph.node(eid).params.set("auto", False)
        assert export_roots(graph) == []
        unwired, _eid, _ptid = _auto_export_graph(tmp_path, wired=False)
        assert export_roots(unwired) == []

    def test_writes_on_first_frame_only(self, tmp_path, capsys):
        graph, eid, ptid = _auto_export_graph(tmp_path)
        scene = HeadlessScene(
            graph,
            graph.node(ptid),
            render_roots(graph, ptid),
            window_size=(64, 64),
            viewport=FakeViewport(),
        )
        assert scene.export_roots == [eid]
        scene.render_frame()
        target = tmp_path / "out.csv"
        assert target.exists()
        assert f"export: {target}" in capsys.readouterr().err
        target.unlink()
        scene.render_frame()
        assert not target.exists()

    def test_written_file_dirties_a_cache_reader_evaluated_in_the_same_frame(
        self, tmp_path, monkeypatch
    ):
        import _pva.base.nodes.readers as readers_mod
        from _pva.base.settings import Settings
        from _pva.tests.helpers import write_mas_file

        settings = Settings(tmp_path / "settings.yaml")
        folder = tmp_path / "exports"
        folder.mkdir()
        settings.set("data.export_directory", str(folder))
        monkeypatch.setattr(readers_mod, "get_settings", lambda: settings)
        write_mas_file(folder / "br001.h5")

        graph, eid, ptid = _auto_export_graph(folder)
        reader = MASFileNode()
        reader.params.set("source", "cache")
        reader.params.set("quantities", [{"name": "br"}])
        rid = graph.add_node(reader)
        read = graph.add_node(ReadNode())
        plot = graph.add_node(PlotNode())
        graph.connect(rid, read, "reader")
        graph.connect(read, plot, "in")
        graph.connect(plot, ptid, "scene")
        scene = HeadlessScene(
            graph,
            graph.node(ptid),
            render_roots(graph, ptid),
            window_size=(64, 64),
            viewport=FakeViewport(),
        )
        graph.evaluate(scene.roots)
        assert not graph.node(read).dirty
        hits: list[tuple[int, ...]] = []
        original = Graph.files_changed

        def spy(self, paths):
            hit = original(self, paths)
            hits.append(hit)
            return hit

        monkeypatch.setattr(Graph, "files_changed", spy)
        graph.node(eid).mark_dirty()
        scene.render_frame()
        assert (folder / "out.csv").exists()
        assert rid in hits[0]
        assert not graph.node(read).dirty
        assert plot in scene.last_payloads

    def test_failing_export_raises_naming_the_exporter(self, tmp_path):
        graph, eid, ptid = _auto_export_graph(tmp_path / "missing" / "deeper")
        graph.node(eid).title = "Retrace CSV"
        scene = HeadlessScene(
            graph,
            graph.node(ptid),
            render_roots(graph, ptid),
            window_size=(64, 64),
            viewport=FakeViewport(),
        )
        # An unwritable folder: a regular file stands where the folder should be.
        blocker = tmp_path / "missing"
        blocker.write_text("x")
        with pytest.raises(PvaError, match="Retrace CSV"):
            scene.render_frame()


# ---------------------------------------------------------------------------
# HeadlessScene.render_frame
# ---------------------------------------------------------------------------


class TestHeadlessSceneRenderFrame:
    """``Graph`` is ``__slots__``-only (no per-instance ``__dict__``),
    so these tests replace ``Graph.evaluate`` at the class level via
    ``monkeypatch`` (auto-restored) rather than shadowing it on the
    instance."""

    def test_skips_identity_unchanged_render_spec(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        graph, _sid, pid, ptid = _sphere_plot_graph()
        spec = RenderSpec(node_id=pid, call="add_mesh_dataset", data=object())
        fixed = PassResult(root_payloads={pid: spec})
        monkeypatch.setattr(Graph, "evaluate", lambda self, roots, **kw: fixed)
        viewport = FakeViewport()
        scene = HeadlessScene(
            graph, graph.node(ptid), [pid], window_size=(64, 64), viewport=viewport
        )
        scene.render_frame()
        scene.render_frame()
        assert viewport.calls.count(("execute_spec", pid)) == 1
        assert viewport.plotter.render_calls == 2

    def test_recommits_when_payload_identity_changes(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        graph, _sid, pid, ptid = _sphere_plot_graph()
        spec_a = RenderSpec(node_id=pid, call="add_mesh_dataset", data=object())
        spec_b = RenderSpec(node_id=pid, call="add_mesh_dataset", data=object())
        calls = iter(
            [
                PassResult(root_payloads={pid: spec_a}),
                PassResult(root_payloads={pid: spec_b}),
            ]
        )
        monkeypatch.setattr(Graph, "evaluate", lambda self, roots, **kw: next(calls))
        viewport = FakeViewport()
        scene = HeadlessScene(
            graph, graph.node(ptid), [pid], window_size=(64, 64), viewport=viewport
        )
        scene.render_frame()
        scene.render_frame()
        assert viewport.calls.count(("execute_spec", pid)) == 2

    def test_dispatches_camera_spec_and_render_spec_and_none(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        graph = Graph()
        cid = graph.add_node(CameraNode())
        ptid = graph.add_node(XYZPlotterNode())
        graph.node(cid).params.set("active", True)
        graph.connect(cid, ptid, "scene")
        camera_spec = CameraSpec(
            node_id=cid, position=(2.0, 0.0, 0.0), focal=None, active=True
        )
        result = PassResult(root_payloads={cid: camera_spec})
        monkeypatch.setattr(Graph, "evaluate", lambda self, roots, **kw: result)
        viewport = FakeViewport()
        scene = HeadlessScene(
            graph, graph.node(ptid), [cid], window_size=(64, 64), viewport=viewport
        )
        scene.render_frame()
        assert viewport.calls == [("apply_camera", cid)]

    def test_camera_commits_after_render_specs_regardless_of_root_order(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        graph = Graph()
        cid = graph.add_node(CameraNode())
        sid = graph.add_node(SphereNode())
        pid = graph.add_node(PlotNode())
        ptid = graph.add_node(XYZPlotterNode())
        graph.node(cid).params.set("active", True)
        graph.connect(sid, pid, "in")
        graph.connect(cid, ptid, "scene")
        graph.connect(pid, ptid, "scene")
        camera_spec = CameraSpec(
            node_id=cid, position=(1.0, 0.0, 0.0), focal=None, active=True
        )
        render_spec = RenderSpec(node_id=pid, call="add_mesh_dataset", data=object())
        result = PassResult(root_payloads={cid: camera_spec, pid: render_spec})
        monkeypatch.setattr(Graph, "evaluate", lambda self, roots, **kw: result)
        viewport = FakeViewport()
        scene = HeadlessScene(
            graph, graph.node(ptid), [cid, pid], window_size=(64, 64), viewport=viewport
        )
        scene.render_frame()
        assert viewport.calls.index(("execute_spec", pid)) < viewport.calls.index(
            ("apply_camera", cid)
        )

    def test_camera_commits_after_plotter_params(self, monkeypatch: pytest.MonkeyPatch):
        graph = Graph()
        cid = graph.add_node(CameraNode())
        ptid = graph.add_node(XYZPlotterNode())
        graph.node(cid).params.set("active", True)
        graph.node(ptid).params.set("show_sun", True)
        graph.connect(cid, ptid, "scene")
        camera_spec = CameraSpec(
            node_id=cid, position=(1.0, 0.0, 0.0), focal=None, active=True
        )
        result = PassResult(root_payloads={cid: camera_spec})
        monkeypatch.setattr(Graph, "evaluate", lambda self, roots, **kw: result)
        viewport = FakeViewport()
        scene = HeadlessScene(
            graph, graph.node(ptid), [cid], window_size=(64, 64), viewport=viewport
        )
        scene.render_frame()
        assert viewport.calls.index(("set_show_sun", 1)) < viewport.calls.index(
            ("apply_camera", cid)
        )

    def test_unchanged_active_camera_is_reapplied_not_the_pose(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import _pva.headless as headless_mod

        graph = Graph()
        cid = graph.add_node(CameraNode())
        ptid = graph.add_node(XYZPlotterNode())
        graph.node(cid).params.set("active", True)
        graph.connect(cid, ptid, "scene")
        camera_spec = CameraSpec(
            node_id=cid, position=(1.0, 0.0, 0.0), focal=None, active=True
        )
        result = PassResult(root_payloads={cid: camera_spec})
        monkeypatch.setattr(Graph, "evaluate", lambda self, roots, **kw: result)
        pose_calls = []
        monkeypatch.setattr(
            headless_mod,
            "apply_pose",
            lambda plotter, pose: pose_calls.append(pose),
        )
        pose = CameraPose(
            position=(0.0, 0.0, 1.0),
            focal=(0.0, 0.0, 0.0),
            up=(0.0, 1.0, 0.0),
            view_angle=30.0,
            parallel=False,
        )
        viewport = FakeViewport()
        scene = HeadlessScene(
            graph,
            graph.node(ptid),
            [cid],
            window_size=(64, 64),
            pose=pose,
            viewport=viewport,
        )
        scene.render_frame()
        scene.render_frame()
        assert viewport.calls.count(("apply_camera", cid)) == 2
        assert pose_calls == []

    def test_pose_still_applies_without_a_camera_node(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import _pva.headless as headless_mod

        graph, _sid, pid, ptid = _sphere_plot_graph()
        spec = RenderSpec(node_id=pid, call="add_mesh_dataset", data=object())
        fixed = PassResult(root_payloads={pid: spec})
        monkeypatch.setattr(Graph, "evaluate", lambda self, roots, **kw: fixed)
        pose_calls = []
        monkeypatch.setattr(
            headless_mod,
            "apply_pose",
            lambda plotter, pose: pose_calls.append(pose),
        )
        pose = CameraPose(
            position=(0.0, 0.0, 1.0),
            focal=(0.0, 0.0, 0.0),
            up=(0.0, 1.0, 0.0),
            view_angle=30.0,
            parallel=False,
        )
        viewport = FakeViewport()
        scene = HeadlessScene(
            graph,
            graph.node(ptid),
            [pid],
            window_size=(64, 64),
            pose=pose,
            viewport=viewport,
        )
        scene.render_frame()
        scene.render_frame()
        assert len(pose_calls) == 2

    def test_inactive_camera_does_not_suppress_the_pose(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import _pva.headless as headless_mod

        graph = Graph()
        cid = graph.add_node(CameraNode())
        ptid = graph.add_node(XYZPlotterNode())
        graph.connect(cid, ptid, "scene")
        camera_spec = CameraSpec(
            node_id=cid, position=(1.0, 0.0, 0.0), focal=None, active=False
        )
        result = PassResult(root_payloads={cid: camera_spec})
        monkeypatch.setattr(Graph, "evaluate", lambda self, roots, **kw: result)
        pose_calls = []
        monkeypatch.setattr(
            headless_mod,
            "apply_pose",
            lambda plotter, pose: pose_calls.append(pose),
        )
        pose = CameraPose(
            position=(0.0, 0.0, 1.0),
            focal=(0.0, 0.0, 0.0),
            up=(0.0, 1.0, 0.0),
            view_angle=30.0,
            parallel=False,
        )
        viewport = FakeViewport()
        scene = HeadlessScene(
            graph,
            graph.node(ptid),
            [cid],
            window_size=(64, 64),
            pose=pose,
            viewport=viewport,
        )
        scene.render_frame()
        assert pose_calls == [pose]
        assert scene._last_camera is None
        assert viewport.calls == [("apply_camera", cid)]

    def test_none_payload_removes_the_actor(self, monkeypatch: pytest.MonkeyPatch):
        graph, _sid, pid, ptid = _sphere_plot_graph()
        result = PassResult(root_payloads={pid: None})
        monkeypatch.setattr(Graph, "evaluate", lambda self, roots, **kw: result)
        viewport = FakeViewport()
        scene = HeadlessScene(
            graph, graph.node(ptid), [pid], window_size=(64, 64), viewport=viewport
        )
        scene.render_frame()
        assert viewport.calls == [("remove_actor", pid)]

    def test_failed_root_raises_naming_the_node(self, monkeypatch: pytest.MonkeyPatch):
        from _pva.base.errors import PvaError

        graph, _sid, pid, ptid = _sphere_plot_graph()
        result = PassResult(failed={pid: "boom"})
        monkeypatch.setattr(Graph, "evaluate", lambda self, roots, **kw: result)
        scene = HeadlessScene(
            graph,
            graph.node(ptid),
            [pid],
            window_size=(64, 64),
            viewport=FakeViewport(),
        )
        with pytest.raises(PvaError, match="boom"):
            scene.render_frame()


# ---------------------------------------------------------------------------
# End-to-end: python -m _pva.run --headless ...
# ---------------------------------------------------------------------------


def _run_cli(args: list[str], tmp_path: Path, *, timeout: float = 120.0):
    env = dict(os.environ)
    env["PVA_HOME"] = str(tmp_path / "pva_home")
    env["QT_QPA_PLATFORM"] = "offscreen"
    return subprocess.run(
        [sys.executable, "-m", "_pva.run", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


@pytest.fixture()
def animate_session(tmp_path: Path) -> Path:
    """Sphere -> Plot -> XYZ Plotter plus two saved animations: a
    4-step FLOAT range driver ("orbit") and a zipped FLOAT+CHOICE pair
    ("zipped-test"), both 4 frames."""
    graph, sid, pid, _ptid = _sphere_plot_graph()
    orbit = Driver(
        node_id=sid,
        param="radius",
        component=None,
        mode="range",
        start=1.0,
        stop=2.5,
        steps=4,
        values=(),
    )
    graph.add_animation("orbit", None, [orbit], width=256, height=192)

    radius_driver = Driver(
        node_id=sid,
        param="radius",
        component=None,
        mode="range",
        start=1.0,
        stop=2.5,
        steps=4,
        values=(),
    )
    style_driver = Driver(
        node_id=pid,
        param="style",
        component=None,
        mode="list",
        start=None,
        stop=None,
        steps=None,
        values=("surface", "wireframe", "points", "surface"),
    )
    graph.add_animation(
        "zipped-test",
        None,
        [radius_driver, style_driver],
        combine="zipped",
        width=256,
        height=192,
    )

    session_path = tmp_path / "session.pyv"
    save_session(graph, session_path)
    return session_path


class TestSavedViewportScene:
    def test_letterbox_applied_once_before_any_camera(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        graph, _sid, pid, ptid = _sphere_plot_graph()
        cid = graph.add_node(CameraNode())
        result = PassResult(
            root_payloads={
                pid: RenderSpec(pid, "add_mesh", object()),
                cid: CameraSpec(
                    node_id=cid, position=(2.0, 0.0, 0.0), focal=None, active=True
                ),
            }
        )
        monkeypatch.setattr(Graph, "evaluate", lambda self, roots, **kw: result)
        viewport = FakeViewport()
        scene = HeadlessScene(
            graph,
            graph.node(ptid),
            [pid, cid],
            window_size=(64, 64),
            letterbox=1.5,
            viewport=viewport,
        )
        scene.render_frame()
        scene.render_frame()
        names = [name for name, _ in viewport.calls]
        assert names.count("apply_letterbox") == 1
        assert names.index("apply_letterbox") < names.index("apply_camera")


class TestInitialView:
    _POSE = {
        "position": [1.0, 0.0, 0.0],
        "focal": [0.0, 0.0, 0.0],
        "up": [0.0, 0.0, 1.0],
        "view_angle": 30.0,
        "parallel": False,
    }

    def _anim(self, camera=None, camera_view=None):
        from types import SimpleNamespace

        return SimpleNamespace(camera=camera, camera_view=camera_view)

    def _views(self):
        from _pva.base.camera_views import CameraView

        view_pose = dict(self._POSE, position=[7.0, 0.0, 0.0])
        return {"Far": CameraView("Far", view_pose, "los", True, 2.0)}, view_pose

    def test_named_view_wins_with_its_letterbox(self):
        from _pva.headless import _initial_view

        views, view_pose = self._views()
        anim = self._anim(camera=self._POSE, camera_view="Far")
        assert _initial_view(anim, None, views) == (view_pose, 2.0)

    def test_missing_name_uses_recorded_camera_and_warns_once(self, capsys):
        from _pva.headless import _initial_view

        views, _ = self._views()
        anim = self._anim(camera=self._POSE, camera_view="Gone")
        assert _initial_view(anim, None, views) == (self._POSE, None)
        err = capsys.readouterr().err
        assert err.count("'Gone'") == 1

    def test_camera_only(self):
        from _pva.headless import _initial_view

        assert _initial_view(self._anim(camera=self._POSE), None) == (self._POSE, None)

    def test_saved_entry_then_none(self):
        from _pva.base.session import ViewportCamera
        from _pva.headless import _initial_view

        saved_pose = dict(self._POSE, position=[9.0, 0.0, 0.0])
        saved = ViewportCamera(1, saved_pose, "fov", False, 1.5)
        assert _initial_view(self._anim(), saved) == (saved_pose, 1.5)
        assert _initial_view(self._anim(), None) == (None, None)

    def test_saved_view_beats_the_viewport_entry(self):
        from _pva.base.session import ViewportCamera
        from _pva.headless import _initial_view

        views, view_pose = self._views()
        saved = ViewportCamera(1, dict(self._POSE), "fov", False, 1.5)
        anim = self._anim(camera_view="Far")
        assert _initial_view(anim, saved, views) == (view_pose, 2.0)


class TestScreenshotEndToEnd:
    def test_screenshot_writes_a_png_at_the_requested_size(self, tmp_path: Path):
        graph, _sid, _pid, _ptid = _sphere_plot_graph()
        session_path = tmp_path / "s.pyv"
        save_session(graph, session_path)
        out = tmp_path / "out.png"

        result = _run_cli(
            [
                "--headless",
                str(session_path),
                "--screenshot",
                str(out),
                "--size",
                "300x200",
            ],
            tmp_path,
        )

        assert result.returncode == 0, result.stderr
        assert "PVA_DONE" in result.stdout
        assert out.exists()
        with Image.open(out) as img:
            assert img.size == (300, 200)


class TestExportSceneEndToEnd:
    def _export(self, tmp_path: Path, name: str, *extra: str):
        graph, _sid, _pid, _ptid = _sphere_plot_graph()
        session_path = tmp_path / "s.pyv"
        save_session(graph, session_path)
        out = tmp_path / f"{name}.gltf"
        result = _run_cli(
            ["--headless", str(session_path), "--export-scene", str(out), *extra],
            tmp_path,
        )
        assert result.returncode == 0, result.stderr
        assert "PVA_DONE" in result.stdout
        return out, json.loads(out.with_suffix(".scene.json").read_text())

    def test_writes_gltf_and_sidecar(self, tmp_path: Path):
        out, sidecar = self._export(tmp_path, "scene")
        assert len(json.loads(out.read_text())["meshes"]) >= 1
        assert sidecar["version"] == 1
        assert sidecar["rotation"] == "pyvista_export_gltf"
        assert len(sidecar["actors"]) == 1
        actor = sidecar["actors"][0]
        assert actor["kind"] == "surface"
        assert actor["title"] == "Plot"
        assert actor["index"] == 0
        # The sphere is uncolored, so it carries a solid color, not a colormap.
        assert actor["colormap"] is None
        assert len(actor["color"]) == 3
        assert {"position", "focal_point", "up", "view_angle", "clipping_range", "parallel"} <= set(
            sidecar["camera"]
        )

    def test_zoom_narrows_the_view_angle_without_moving_the_camera(
        self, tmp_path: Path
    ):
        # camera.zoom(F) divides the view angle by F and leaves the position
        # and focal point where the fit put them.
        _out, plain = self._export(tmp_path, "plain", "--zoom", "1.0")
        _out, zoomed = self._export(tmp_path, "zoomed", "--zoom", "2.0")
        assert zoomed["camera"]["view_angle"] == pytest.approx(
            plain["camera"]["view_angle"] / 2.0
        )
        assert zoomed["camera"]["position"] == pytest.approx(
            plain["camera"]["position"]
        )
        assert zoomed["camera"]["focal_point"] == pytest.approx(
            plain["camera"]["focal_point"]
        )


class TestScreenshotUsesSavedViewport:
    def test_saved_pose_changes_the_screenshot(self, tmp_path: Path):
        from _pva.base.session import ViewportCamera

        graph, _sid, _pid, ptid = _sphere_plot_graph()
        plain = tmp_path / "plain.pyv"
        save_session(graph, plain)
        pose = {
            "position": [8.0, 0.0, 0.0],
            "focal": [0.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "view_angle": 30.0,
            "parallel": False,
        }
        viewed = tmp_path / "viewed.pyv"
        save_session(
            graph,
            viewed,
            viewports=[ViewportCamera(ptid, pose, "explicit", False, None)],
        )
        shots = {}
        for name, path in (("plain", plain), ("viewed", viewed)):
            out = tmp_path / f"{name}.png"
            result = _run_cli(
                ["--headless", str(path), "--screenshot", str(out), "--size", "120x90"],
                tmp_path,
            )
            assert result.returncode == 0, result.stderr
            with Image.open(out) as img:
                shots[name] = img.convert("RGB").tobytes()
        assert shots["plain"] != shots["viewed"]


class TestAnimateEndToEnd:
    def test_animate_renders_frames_and_a_movie(
        self, animate_session: Path, tmp_path: Path
    ):
        frames_dir = tmp_path / "frames"
        out = tmp_path / "movie.mp4"

        result = _run_cli(
            [
                "--headless",
                str(animate_session),
                "--animate",
                "orbit",
                "--out",
                str(out),
                "--jobs",
                "2",
                "--keep-frames",
                "--frames-dir",
                str(frames_dir),
            ],
            tmp_path,
        )

        assert result.returncode == 0, result.stderr
        frames = sorted(frames_dir.glob("frame-*.png"))
        assert len(frames) == 4
        assert out.exists() and out.stat().st_size > 0
        progress = [
            line
            for line in result.stdout.splitlines()
            if line.startswith("PVA_PROGRESS")
        ]
        assert progress, result.stdout
        assert progress[-1] == "PVA_PROGRESS 4 4"
        assert "PVA_DONE" in result.stdout

    def test_zipped_combine_also_renders_four_frames(
        self, animate_session: Path, tmp_path: Path
    ):
        frames_dir = tmp_path / "zframes"
        out = tmp_path / "zmovie.mp4"

        result = _run_cli(
            [
                "--headless",
                str(animate_session),
                "--animate",
                "zipped-test",
                "--out",
                str(out),
                "--jobs",
                "1",
                "--keep-frames",
                "--frames-dir",
                str(frames_dir),
            ],
            tmp_path,
        )

        assert result.returncode == 0, result.stderr
        frames = sorted(frames_dir.glob("frame-*.png"))
        assert len(frames) == 4
        assert out.exists() and out.stat().st_size > 0

    def test_unknown_animation_name_errors(self, animate_session: Path, tmp_path: Path):
        result = _run_cli(
            ["--headless", str(animate_session), "--animate", "nosuchname"], tmp_path
        )
        assert result.returncode == 1
        assert "PVA_ERROR" in result.stdout

    def test_animate_with_yaml_spec_file(self, tmp_path: Path):
        graph, sid, _pid, _ptid = _sphere_plot_graph()
        session_path = tmp_path / "s.pyv"
        save_session(graph, session_path)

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
        anim = Animation(
            id=1,
            name="from-yaml",
            plotter_id=None,
            drivers=(driver,),
            width=256,
            height=192,
        )
        spec_path = tmp_path / "spec.yaml"
        spec_path.write_text(yaml.safe_dump(animation_entry(anim)))

        frames_dir = tmp_path / "yaml_frames"
        out = tmp_path / "yaml_movie.mp4"
        result = _run_cli(
            [
                "--headless",
                str(session_path),
                "--animate",
                str(spec_path),
                "--out",
                str(out),
                "--jobs",
                "1",
                "--frames-dir",
                str(frames_dir),
            ],
            tmp_path,
        )

        assert result.returncode == 0, result.stderr
        assert out.exists() and out.stat().st_size > 0
        assert "PVA_DONE" in result.stdout

    def test_yaml_spec_without_bitrate_renders(self, tmp_path: Path):
        """A hand-written (or pre-bitrate) YAML spec omitting
        ``bitrate`` still renders -- it reads as :data:`~_pva.base.
        animation.DEFAULT_BITRATE`, the default libopenh264 codec's
        own knob."""
        graph, sid, _pid, _ptid = _sphere_plot_graph()
        session_path = tmp_path / "s.pyv"
        save_session(graph, session_path)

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
        anim = Animation(
            id=1,
            name="from-yaml-no-bitrate",
            plotter_id=None,
            drivers=(driver,),
            width=256,
            height=192,
        )
        entry = animation_entry(anim)
        del entry["bitrate"]
        spec_path = tmp_path / "spec.yaml"
        spec_path.write_text(yaml.safe_dump(entry))

        frames_dir = tmp_path / "no_bitrate_frames"
        out = tmp_path / "no_bitrate_movie.mp4"
        result = _run_cli(
            [
                "--headless",
                str(session_path),
                "--animate",
                str(spec_path),
                "--out",
                str(out),
                "--jobs",
                "1",
                "--frames-dir",
                str(frames_dir),
            ],
            tmp_path,
        )

        assert result.returncode == 0, result.stderr
        assert out.exists() and out.stat().st_size > 0
        assert "PVA_DONE" in result.stdout


class TestRunAnimateZeroDrivers:
    def test_zero_drivers_raises_before_rendering(self, tmp_path: Path):
        import _pva.headless as headless_mod
        from _pva.base.errors import PvaError
        from _pva.base.settings import load_user_settings

        graph, _sid, _pid, _ptid = _sphere_plot_graph()
        graph.add_animation("empty", None, [], width=256, height=192)
        settings, _problem = load_user_settings()
        frames_dir = tmp_path / "frames"
        args = HeadlessArgs(
            session=tmp_path / "unused.pyv",
            screenshot=None,
            animate="empty",
            out=tmp_path / "m.mp4",
            plotter=None,
            size=None,
            jobs=1,
            frames_dir=frames_dir,
            keep_frames=False,
        )

        with pytest.raises(PvaError, match="no drivers"):
            headless_mod._run_animate(args, settings, graph)
        assert not frames_dir.exists()


class TestAnimateSavedCameraView:
    def test_camera_views_file_changes_the_first_frame(self, tmp_path: Path):
        from _pva.base.camera_views import CameraView, save_camera_views

        graph, sid, _pid, _ptid = _sphere_plot_graph()
        driver = Driver(
            node_id=sid,
            param="radius",
            component=None,
            mode="range",
            start=1.0,
            stop=2.0,
            steps=2,
            values=(),
        )
        graph.add_animation("plain", None, [driver], width=128, height=96)
        graph.add_animation(
            "viewed", None, [driver], width=128, height=96, camera_view="Far"
        )
        session_path = tmp_path / "s.pyv"
        save_session(graph, session_path)
        pose = {
            "position": [12.0, 0.0, 0.0],
            "focal": [0.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "view_angle": 30.0,
            "parallel": False,
        }
        save_camera_views(
            [CameraView("Far", pose, "explicit", False, None)],
            tmp_path / "pva_home" / "user-settings" / "camera-views.yaml",
        )
        shots = {}
        for name in ("plain", "viewed"):
            frames_dir = tmp_path / f"{name}-frames"
            result = _run_cli(
                [
                    "--headless",
                    str(session_path),
                    "--animate",
                    name,
                    "--jobs",
                    "1",
                    "--frames-only",
                    "--frames-dir",
                    str(frames_dir),
                ],
                tmp_path,
            )
            assert result.returncode == 0, result.stderr
            with Image.open(frames_dir / "frame-00000.png") as img:
                shots[name] = img.convert("RGB").tobytes()
        assert shots["plain"] != shots["viewed"]


class TestAnimateFirstFrame:
    """Frame 0 renders once, in the parent process, before any worker
    starts (:func:`~_pva.headless._render_first_frame`)."""

    def test_frame_zero_renders_first_and_progress_reports_it(
        self, animate_session: Path, tmp_path: Path, capsys: pytest.CaptureFixture
    ):
        import _pva.headless as headless_mod

        frames_dir = tmp_path / "frames"
        args = HeadlessArgs(
            session=animate_session,
            screenshot=None,
            animate="orbit",
            out=tmp_path / "m.mp4",
            plotter=None,
            size=None,
            jobs=1,
            frames_dir=frames_dir,
            keep_frames=True,
        )
        code = headless_mod.run_headless(args)
        assert code == 0

        lines = capsys.readouterr().out.splitlines()
        progress_lines = [line for line in lines if line.startswith("PVA_PROGRESS")]
        assert progress_lines[0] == "PVA_PROGRESS 1 4"
        assert any(line.startswith("PVA_JOBS") for line in lines)
        assert (frames_dir / "frame-00000.png").exists()

    def test_resolve_jobs_sees_the_measured_footprint_and_remaining_count(
        self, animate_session: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import _pva.headless as headless_mod

        calls: list[tuple] = []
        real_resolve_jobs = headless_mod.resolve_jobs

        def _spy_resolve_jobs(configured, n_remaining, **kwargs):
            calls.append((configured, n_remaining, kwargs))
            return real_resolve_jobs(configured, n_remaining, **kwargs)

        monkeypatch.setattr(headless_mod, "resolve_jobs", _spy_resolve_jobs)

        args = HeadlessArgs(
            session=animate_session,
            screenshot=None,
            animate="orbit",
            out=tmp_path / "m.mp4",
            plotter=None,
            size=None,
            jobs=1,
            frames_dir=tmp_path / "frames",
            keep_frames=False,
        )
        code = headless_mod.run_headless(args)

        assert code == 0
        assert len(calls) == 1
        _configured, n_remaining, kwargs = calls[0]
        assert n_remaining == 3
        assert kwargs["footprint"] > 0


class TestAnimateParentReleasesGraph:
    """The parent's own graph is disposed before any worker pool is
    created (:func:`~_pva.headless._render_first_frame`'s
    ``clear_cache``/``dispose`` sweep) -- rendering the remaining
    frames must never hold two copies of the graph's resources (a
    Tracer's mapfl subprocess, a fileset reader's open handles) at
    once."""

    def test_graph_disposed_before_worker_pool_starts(
        self, animate_session: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import _pva.headless as headless_mod

        events: list[str] = []

        for cls in (SphereNode, PlotNode, XYZPlotterNode):
            real_dispose = cls.dispose

            def _make_spy(real):
                def _spy(self, *args: object, **kwargs: object) -> None:
                    events.append("dispose")
                    return real(self, *args, **kwargs)

                return _spy

            monkeypatch.setattr(cls, "dispose", _make_spy(real_dispose))

        class FakePool:
            def __init__(self, *args: object, **kwargs: object) -> None:
                events.append("pool_created")

            def __enter__(self):
                return self

            def __exit__(self, *exc: object) -> bool:
                return False

            def imap_unordered(self, func, iterable):
                return [func(chunk) for chunk in iterable]

        monkeypatch.setattr(headless_mod, "_worker_pool", lambda jobs: FakePool())
        # This test is about dispose-before-pool ordering, not memory
        # sizing -- stub resolve_jobs so a pool is always created
        # (the real function may size down to 1 on a machine whose
        # available memory is small relative to this footprint, in
        # which case no pool is ever built and the ordering below is
        # never exercised).
        monkeypatch.setattr(headless_mod, "resolve_jobs", lambda *a, **k: 2)

        args = HeadlessArgs(
            session=animate_session,
            screenshot=None,
            animate="orbit",
            out=tmp_path / "m.mp4",
            plotter=None,
            size=None,
            jobs=2,
            frames_dir=tmp_path / "frames",
            keep_frames=False,
        )
        code = headless_mod.run_headless(args)

        assert code == 0
        assert "dispose" in events
        assert "pool_created" in events
        assert events.index("dispose") < events.index("pool_created")


class TestFailingNodeEndToEnd:
    def test_a_failing_plot_reports_pva_error_naming_the_node(self, tmp_path: Path):
        graph = Graph()
        reader = MASFileNode()
        reader.params.set("path", str(tmp_path / "missing.h5"))
        rid = graph.add_node(reader)
        readid = graph.add_node(ReadNode())
        pid = graph.add_node(PlotNode())
        ptid = graph.add_node(XYZPlotterNode())
        graph.connect(rid, readid, "reader")
        graph.connect(readid, pid, "in")
        graph.connect(pid, ptid, "scene")
        graph.main_plotter_id = ptid
        session_path = tmp_path / "fail.pyv"
        save_session(graph, session_path)

        out = tmp_path / "out.png"
        result = _run_cli(
            ["--headless", str(session_path), "--screenshot", str(out)], tmp_path
        )

        assert result.returncode == 1
        assert "PVA_ERROR" in result.stdout
        assert "MAS File" in result.stdout
        assert not out.exists()


class TestCanceledAnimateCleansFramesDir:
    """A ``SIGTERM``/``SIGINT`` (``_Terminated``/``KeyboardInterrupt``)
    mid-render must not leave a half-rendered frames directory behind
    -- the same keep-frames rule the success path applies.  Drives
    ``run_headless`` directly (in-process, ``--jobs 1`` so no real pool
    is involved) with ``_render_chunk`` monkeypatched to raise, rather
    than actually sending a signal to a subprocess."""

    def _session_and_animation(self, tmp_path: Path) -> Path:
        graph, sid, _pid, _ptid = _sphere_plot_graph()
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
        graph.add_animation("orbit", None, [driver])
        session_path = tmp_path / "s.pyv"
        save_session(graph, session_path)
        return session_path

    def test_terminated_removes_frames_dir_by_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import _pva.headless as headless_mod

        session_path = self._session_and_animation(tmp_path)
        frames_dir = tmp_path / "frames"

        def _boom(*_args: object, **_kwargs: object) -> int:
            raise headless_mod._Terminated()

        monkeypatch.setattr(headless_mod, "_render_chunk", _boom)

        args = HeadlessArgs(
            session=session_path,
            screenshot=None,
            animate="orbit",
            out=tmp_path / "m.mp4",
            plotter=None,
            size=None,
            jobs=1,
            frames_dir=frames_dir,
            keep_frames=False,
        )
        code = headless_mod.run_headless(args)

        assert code == 130
        assert not frames_dir.exists()

    def test_keep_frames_survives_termination(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import _pva.headless as headless_mod

        session_path = self._session_and_animation(tmp_path)
        frames_dir = tmp_path / "frames"

        def _boom(*_args: object, **_kwargs: object) -> int:
            raise headless_mod._Terminated()

        monkeypatch.setattr(headless_mod, "_render_chunk", _boom)

        args = HeadlessArgs(
            session=session_path,
            screenshot=None,
            animate="orbit",
            out=tmp_path / "m.mp4",
            plotter=None,
            size=None,
            jobs=1,
            frames_dir=frames_dir,
            keep_frames=True,
        )
        code = headless_mod.run_headless(args)

        assert code == 130
        assert frames_dir.exists()

    def test_keyboard_interrupt_also_cleans_up(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import _pva.headless as headless_mod

        session_path = self._session_and_animation(tmp_path)
        frames_dir = tmp_path / "frames"

        def _boom(*_args: object, **_kwargs: object) -> int:
            raise KeyboardInterrupt()

        monkeypatch.setattr(headless_mod, "_render_chunk", _boom)

        args = HeadlessArgs(
            session=session_path,
            screenshot=None,
            animate="orbit",
            out=tmp_path / "m.mp4",
            plotter=None,
            size=None,
            jobs=1,
            frames_dir=frames_dir,
            keep_frames=False,
        )
        code = headless_mod.run_headless(args)

        assert code == 130
        assert not frames_dir.exists()


class TestEncodeFailureKeepsFrames:
    """A failure to find or run ffmpeg must not silently swallow the
    render: the frames directory (3 real rendered frames) is kept
    regardless of ``--keep-frames``, and exactly one ``PVA_ERROR`` line
    names it.  Drives ``run_headless`` directly (in-process, ``--jobs
    1``), letting the first three frames render for real and only
    monkeypatching the ffmpeg stage itself."""

    def _session_and_animation(self, tmp_path: Path) -> Path:
        graph, sid, _pid, _ptid = _sphere_plot_graph()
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
        graph.add_animation("orbit", None, [driver], width=256, height=192)
        session_path = tmp_path / "s.pyv"
        save_session(graph, session_path)
        return session_path

    def test_missing_ffmpeg_reports_error_and_keeps_frames(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture,
    ):
        import _pva.headless as headless_mod
        from _pva.base.errors import PvaError

        session_path = self._session_and_animation(tmp_path)
        frames_dir = tmp_path / "frames"

        def _missing(_settings: object) -> str:
            raise PvaError(
                "ffmpeg not found (set the capture.ffmpeg setting or "
                "install ffmpeg on PATH)"
            )

        monkeypatch.setattr(headless_mod, "find_ffmpeg", _missing)

        args = HeadlessArgs(
            session=session_path,
            screenshot=None,
            animate="orbit",
            out=tmp_path / "m.mp4",
            plotter=None,
            size=None,
            jobs=1,
            frames_dir=frames_dir,
            keep_frames=False,
        )
        code = headless_mod.run_headless(args)

        assert code == 1
        error_lines = [
            line
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("PVA_ERROR")
        ]
        assert len(error_lines) == 1
        assert "ffmpeg not found" in error_lines[0]
        assert f"rendered frames kept in {frames_dir}" in error_lines[0]
        assert len(sorted(frames_dir.glob("frame-*.png"))) == 3

    def test_ffmpeg_nonzero_exit_reports_tail_on_one_line(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture,
    ):
        import _pva.headless as headless_mod

        session_path = self._session_and_animation(tmp_path)
        frames_dir = tmp_path / "frames"

        monkeypatch.setattr(headless_mod, "find_ffmpeg", lambda _settings: "ffmpeg")

        def _fake_run(
            command: object, **_kwargs: object
        ) -> subprocess.CompletedProcess:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="a\nb\nc")

        monkeypatch.setattr(headless_mod.subprocess, "run", _fake_run)

        args = HeadlessArgs(
            session=session_path,
            screenshot=None,
            animate="orbit",
            out=tmp_path / "m.mp4",
            plotter=None,
            size=None,
            jobs=1,
            frames_dir=frames_dir,
            keep_frames=False,
        )
        code = headless_mod.run_headless(args)

        assert code == 1
        error_lines = [
            line
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("PVA_ERROR")
        ]
        assert len(error_lines) == 1
        assert error_lines[0] == (
            f"PVA_ERROR ffmpeg failed (exit 1): a | b | c; "
            f"rendered frames kept in {frames_dir}"
        )
        assert len(sorted(frames_dir.glob("frame-*.png"))) == 3

    def test_ffmpeg_oserror_is_reported(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture,
    ):
        import _pva.headless as headless_mod

        session_path = self._session_and_animation(tmp_path)
        frames_dir = tmp_path / "frames"

        monkeypatch.setattr(
            headless_mod, "find_ffmpeg", lambda _settings: "/no/such/ffmpeg"
        )

        def _fake_run(command: object, **_kwargs: object) -> None:
            raise OSError("No such file or directory")

        monkeypatch.setattr(headless_mod.subprocess, "run", _fake_run)

        args = HeadlessArgs(
            session=session_path,
            screenshot=None,
            animate="orbit",
            out=tmp_path / "m.mp4",
            plotter=None,
            size=None,
            jobs=1,
            frames_dir=frames_dir,
            keep_frames=False,
        )
        code = headless_mod.run_headless(args)

        assert code == 1
        error_lines = [
            line
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("PVA_ERROR")
        ]
        assert len(error_lines) == 1
        assert "ffmpeg could not be started" in error_lines[0]
        assert f"rendered frames kept in {frames_dir}" in error_lines[0]
        assert len(sorted(frames_dir.glob("frame-*.png"))) == 3


class TestAnimateWindowDriverEndToEnd:
    """A window (INTRANGE) driver renders end to end: the in-process
    ``--jobs 1`` path (headless needs no logic change of its own,
    since a window driver's assignments are ordinary tuples by the
    time ``frame_assignments`` produces them) and the YAML spec file
    path both round-trip the pair lists."""

    @staticmethod
    def _window_node():
        """A registered node carrying a real INTRANGE ``window``
        parameter (Stack Slice's index window -- unbounded until a
        stack is wired and evaluated, so any ``lo <= hi`` pair
        validates) -- session save/load requires a ``NODE_REGISTRY``
        member (Rule 7), unlike a local test-only ``FunctionNode``."""
        node = StackSliceNode()
        node.params.set("window", (0, 0))
        return node

    def test_animate_window_driver_end_to_end(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import _pva.headless as headless_mod

        graph, sid, pid, ptid = _sphere_plot_graph()
        win_id = graph.add_node(self._window_node())
        driver = Driver(
            node_id=win_id,
            param="window",
            component=None,
            mode="range",
            start=(0, 0),
            stop=(2, 2),
            steps=1,
            values=(),
        )
        graph.add_animation("window-driver", None, [driver], width=256, height=192)
        session_path = tmp_path / "window.pyv"
        save_session(graph, session_path)

        recorded: list[tuple] = []
        real_apply = headless_mod.apply_assignments

        def _spy_apply_assignments(g, assignments):
            recorded.append(tuple(assignments))
            real_apply(g, assignments)

        monkeypatch.setattr(headless_mod, "apply_assignments", _spy_apply_assignments)

        args = HeadlessArgs(
            session=session_path,
            screenshot=None,
            animate="window-driver",
            out=tmp_path / "m.mp4",
            plotter=None,
            size=None,
            jobs=1,
            frames_dir=tmp_path / "frames",
            keep_frames=False,
        )
        code = headless_mod.run_headless(args)

        assert code == 0
        # One apply_assignments call per rendered frame, in frame order;
        # frame 0 renders once, in the parent (_render_first_frame),
        # before the remaining 2 frames render through the chunk path.
        window_values = [
            assignment.value
            for combo in recorded
            for assignment in combo
            if assignment.param == "window"
        ]
        assert window_values == [(0, 0), (1, 1), (2, 2)]
        for value in window_values:
            assert isinstance(value, tuple)

    def test_yaml_spec_parses_window_pair_lists(self, tmp_path: Path):
        graph, sid, pid, ptid = _sphere_plot_graph()
        win_id = graph.add_node(self._window_node())
        session_path = tmp_path / "s.pyv"
        save_session(graph, session_path)

        driver = Driver(
            node_id=win_id,
            param="window",
            component=None,
            mode="range",
            start=(0, 0),
            stop=(4, 4),
            steps=2,
            values=(),
        )
        anim = Animation(
            id=1,
            name="from-yaml",
            plotter_id=None,
            drivers=(driver,),
            width=256,
            height=192,
        )
        entry = animation_entry(anim)
        assert entry["drivers"][0]["start"] == [0, 0]
        assert entry["drivers"][0]["stop"] == [4, 4]
        spec_path = tmp_path / "spec.yaml"
        spec_path.write_text(yaml.safe_dump(entry))

        frames_dir = tmp_path / "yaml_frames"
        out = tmp_path / "yaml_movie.mp4"
        result = _run_cli(
            [
                "--headless",
                str(session_path),
                "--animate",
                str(spec_path),
                "--out",
                str(out),
                "--jobs",
                "1",
                "--keep-frames",
                "--frames-dir",
                str(frames_dir),
            ],
            tmp_path,
        )

        assert result.returncode == 0, result.stderr
        frames = sorted(frames_dir.glob("frame-*.png"))
        assert len(frames) == 3
        assert out.exists() and out.stat().st_size > 0

    def test_range_window_driver_with_integer_endpoints_renders_all_frames(
        self, tmp_path: Path
    ):
        """A RANGE window driver's start/stop may be stored as
        integer-valued pairs (``Parameter._as_python_number`` keeps an
        int input int, so a RANGE pair is not guaranteed to be
        float-typed) -- the same as an INTRANGE pair's shape, which
        ``frame_count``'s graph-free type inference cannot tell apart
        from actual parameter kind. The chunk math is sized from
        ``len(assignments)`` (the real, already-computed per-frame
        list, dispatched by the target parameter's own kind) instead
        of ``frame_count(anim)``, so every frame the driver actually
        produces renders, regardless of the stored endpoint types."""
        from _pva.base.nodes.functions.structural import VSliceNode

        graph, sid, pid, ptid = _sphere_plot_graph()
        vs_id = graph.add_node(VSliceNode())
        driver = Driver(
            node_id=vs_id,
            param="r",
            component=None,
            mode="range",
            start=(0, 0),
            stop=(4, 4),
            steps=4,
            values=(),
        )
        graph.add_animation("range-window", None, [driver], width=256, height=192)
        session_path = tmp_path / "range_window.pyv"
        save_session(graph, session_path)

        frames_dir = tmp_path / "range_frames"
        out = tmp_path / "range_movie.mp4"
        result = _run_cli(
            [
                "--headless",
                str(session_path),
                "--animate",
                "range-window",
                "--out",
                str(out),
                "--jobs",
                "1",
                "--keep-frames",
                "--frames-dir",
                str(frames_dir),
            ],
            tmp_path,
        )

        assert result.returncode == 0, result.stderr
        frames = sorted(frames_dir.glob("frame-*.png"))
        assert len(frames) == 4
        assert out.exists() and out.stat().st_size > 0


class TestAnimateFramesLocations:
    """Where an animation's frames land: a ``tempfile`` scratch folder
    when discarded, the ``<movie stem>-frames`` sibling when kept, an
    explicit ``--frames-dir`` over both, and no ffmpeg at all for a
    frames-only render.  In-process, ``--jobs 1``."""

    def _session(self, tmp_path: Path, **fields: object) -> Path:
        graph, sid, _pid, _ptid = _sphere_plot_graph()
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
        graph.add_animation(
            "orbit", None, [driver], width=64, height=48, **fields
        )
        path = tmp_path / "s.pyv"
        save_session(graph, path)
        return path

    def _args(self, session: Path, out: Path, **over: object) -> HeadlessArgs:
        base: dict[str, object] = dict(
            session=session,
            screenshot=None,
            animate="orbit",
            out=out,
            plotter=None,
            size=None,
            jobs=1,
            frames_dir=None,
            keep_frames=False,
        )
        base.update(over)
        return HeadlessArgs(**base)

    @staticmethod
    def _no_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> list[int]:
        import _pva.headless as headless_mod

        calls: list[int] = []

        def _boom(_settings: object) -> str:
            calls.append(1)
            raise AssertionError("find_ffmpeg must not be called")

        monkeypatch.setattr(headless_mod, "find_ffmpeg", _boom)
        return calls

    def test_discarded_frames_use_a_tempfile_scratch_folder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ):
        import tempfile

        import _pva.headless as headless_mod

        session = self._session(tmp_path)
        made = self._spy_mkdtemp(monkeypatch)
        out = tmp_path / "m.mp4"
        assert headless_mod.run_headless(self._args(session, out)) == 0
        assert len(made) == 1
        assert made[0].name.startswith("pva-animate-")
        assert made[0].resolve().parent == Path(tempfile.gettempdir()).resolve()
        assert not made[0].exists()
        from _pva.base.paths import pva_home

        assert not (pva_home() / "tmp").exists()
        assert not any(pva_home().rglob("frame-*.png"))
        assert out.exists()
        assert not (tmp_path / "m-frames").exists()
        assert "PVA_FRAMES" not in capsys.readouterr().out

    def test_kept_frames_land_beside_the_movie_and_clear_stale_ones(
        self, tmp_path: Path, capsys
    ):
        import _pva.headless as headless_mod

        session = self._session(tmp_path, keep_frames=True)
        out = tmp_path / "m.mp4"
        folder = tmp_path / "m-frames"
        folder.mkdir()
        (folder / "frame-00099.png").write_text("stale")
        (folder / "notes.txt").write_text("keep me")
        assert headless_mod.run_headless(self._args(session, out)) == 0
        assert sorted(p.name for p in folder.glob("frame-*.png")) == [
            "frame-00000.png",
            "frame-00001.png",
            "frame-00002.png",
        ]
        assert (folder / "notes.txt").exists()
        lines = capsys.readouterr().out.splitlines()
        frames_at = lines.index(f"PVA_FRAMES {folder}")
        assert frames_at < lines.index(f"PVA_DONE {out}")
        assert out.exists()

    @staticmethod
    def _spy_mkdtemp(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
        import tempfile

        made: list[Path] = []
        real = tempfile.mkdtemp

        def _spy(*args: object, **kwargs: object) -> str:
            path = real(*args, **kwargs)
            made.append(Path(path))
            return path

        monkeypatch.setattr(tempfile, "mkdtemp", _spy)
        return made

    def test_terminated_removes_the_scratch_folder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import _pva.headless as headless_mod

        session = self._session(tmp_path)
        made = self._spy_mkdtemp(monkeypatch)

        def _boom(*_args: object, **_kwargs: object) -> int:
            raise headless_mod._Terminated()

        monkeypatch.setattr(headless_mod, "_render_chunk", _boom)
        code = headless_mod.run_headless(self._args(session, tmp_path / "m.mp4"))
        assert code == 130
        assert len(made) == 1
        assert not made[0].exists()

    def test_missing_ffmpeg_keeps_the_scratch_folder_and_names_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
    ):
        import _pva.headless as headless_mod
        from _pva.base.errors import PvaError

        session = self._session(tmp_path)
        made = self._spy_mkdtemp(monkeypatch)

        def _missing(_settings: object) -> str:
            raise PvaError("ffmpeg not found")

        monkeypatch.setattr(headless_mod, "find_ffmpeg", _missing)
        code = headless_mod.run_headless(self._args(session, tmp_path / "m.mp4"))
        assert code == 1
        assert len(made) == 1
        assert len(list(made[0].glob("frame-*.png"))) == 3
        errors = [
            line
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("PVA_ERROR")
        ]
        assert len(errors) == 1
        assert f"rendered frames kept in {made[0]}" in errors[0]
        shutil.rmtree(made[0], ignore_errors=True)

    @pytest.mark.parametrize("via_flag", [False, True])
    def test_frames_only_never_runs_ffmpeg(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, via_flag: bool
    ):
        import _pva.headless as headless_mod

        calls = self._no_ffmpeg(monkeypatch)
        session = self._session(tmp_path, **({} if via_flag else {"encode": False}))
        out = tmp_path / "m.mp4"
        args = self._args(session, out, frames_only=via_flag)
        assert headless_mod.run_headless(args) == 0
        folder = tmp_path / "m-frames"
        assert calls == []
        assert not out.exists()
        assert len(list(folder.glob("frame-*.png"))) == 3
        assert f"PVA_DONE {folder}" in capsys.readouterr().out.splitlines()

    def test_explicit_frames_dir_wins_and_is_cleared(self, tmp_path: Path):
        import _pva.headless as headless_mod

        session = self._session(tmp_path, keep_frames=True)
        out = tmp_path / "m.mp4"
        mine = tmp_path / "mine"
        mine.mkdir()
        (mine / "frame-00099.png").write_text("stale")
        args = self._args(session, out, frames_dir=mine)
        assert headless_mod.run_headless(args) == 0
        assert not (mine / "frame-00099.png").exists()
        assert (mine / "frame-00002.png").exists()
        assert not (tmp_path / "m-frames").exists()
