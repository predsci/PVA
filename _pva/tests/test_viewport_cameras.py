"""Tests for ``views/viewport_cameras.py``: collecting and restoring the
session's per-Plotter viewport cameras over stub viewports (Qt- and
pyvista-free)."""

from __future__ import annotations

from types import SimpleNamespace


from _pva.base import Graph
from _pva.base.nodes.plotter import XYZPlotterNode
from _pva.base.session import ViewportCamera
from _pva.views.viewport_cameras import (
    collect_viewport_cameras,
    restore_viewport_cameras,
)


class _Camera:
    def __init__(self, x: float = 1.0) -> None:
        self.position = (x, 2.0, 3.0)
        self.focal_point = (0.0, 0.0, 0.0)
        self.up = (0.0, 0.0, 1.0)
        self.view_angle = 30.0
        self.parallel_projection = False


class _Plotter:
    def __init__(self, x: float = 1.0) -> None:
        self.camera = _Camera(x)
        self.camera_set = False
        self.render_calls = 0

    def render(self) -> None:
        self.render_calls += 1


class _Viewport:
    def __init__(self, x: float = 1.0, letterbox: float | None = None) -> None:
        self.plotter = _Plotter(x)
        self.letterbox_aspect = letterbox
        self.events: list[object] = []

    def set_letterbox(self, aspect: float | None) -> None:
        self.events.append(("letterbox", aspect))
        self.letterbox_aspect = aspect

    def mark_fitted(self) -> None:
        self.events.append("fitted")


class _Tab:
    def __init__(self, states: dict[int, tuple[str, bool, str]] | None = None) -> None:
        self.states = states or {}
        self.restored: list[dict[int, tuple[str, bool, str]]] = []

    def view_state(self, pid: int) -> tuple[str, bool, str]:
        return self.states.get(pid, ("explicit", False, "dolly"))

    def restore_view_states(self, states: dict[int, tuple[str, bool, str]]) -> None:
        self.restored.append(dict(states))


def _ctrl(viewports: dict[int, _Viewport], graph: Graph) -> SimpleNamespace:
    return SimpleNamespace(
        graph_model=SimpleNamespace(base=graph),
        viewport_for_plotter=viewports.get,
    )


def _graph(n: int = 3) -> tuple[Graph, list[int]]:
    graph = Graph()
    ids = []
    for _ in range(n):
        node = XYZPlotterNode()
        graph.add_node(node)
        ids.append(node.id)
    return graph, ids


class TestCollect:
    def test_sorted_entries_with_pose_view_and_letterbox(self) -> None:
        graph, (a, b, c) = _graph()
        viewports = {c: _Viewport(3.0, 1.5), a: _Viewport(1.0, None)}  # b: none
        tab = _Tab({a: ("fov", True, "view_angle"), c: ("los", False, "dolly")})
        got = collect_viewport_cameras(_ctrl(viewports, graph), tab)
        assert [vc.plotter_id for vc in got] == [a, c]
        assert got[0] == ViewportCamera(
            a,
            {
                "position": [1.0, 2.0, 3.0],
                "focal": [0.0, 0.0, 0.0],
                "up": [0.0, 0.0, 1.0],
                "view_angle": 30.0,
                "parallel": False,
            },
            "fov",
            True,
            None,
            "view_angle",
        )
        assert got[1].pose["position"] == [3.0, 2.0, 3.0]
        assert (got[1].view, got[1].solar_north, got[1].letterbox) == ("los", False, 1.5)
        assert got[1].wheel == "dolly"


class TestRestore:
    def _entry(self, pid: int, x: float, **over: object) -> ViewportCamera:
        base = dict(view="fov", solar_north=True, letterbox=1.25, wheel="dolly")
        base.update(over)
        pose = {
            "position": [x, 0.0, 0.0],
            "focal": [0.0, 0.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "view_angle": 45.0,
            "parallel": True,
        }
        return ViewportCamera(pid, pose, **base)

    def test_applies_pose_fits_letterboxes_renders_and_restores_states(self) -> None:
        graph, (a, b, _c) = _graph()
        vp_a, vp_b = _Viewport(), _Viewport()
        tab = _Tab()
        restore_viewport_cameras(
            _ctrl({a: vp_a, b: vp_b}, graph),
            tab,
            [
                self._entry(a, 7.0),
                self._entry(b, 9.0, view="los", solar_north=False, wheel="view_angle"),
            ],
        )
        assert vp_a.plotter.camera.position == (7.0, 0.0, 0.0)
        assert vp_a.plotter.camera.view_angle == 45.0
        assert vp_a.plotter.camera.parallel_projection is True
        assert vp_a.events == ["fitted", ("letterbox", 1.25)]
        assert vp_a.plotter.render_calls == 1
        assert vp_b.plotter.camera.position == (9.0, 0.0, 0.0)
        assert tab.restored == [{a: ("fov", True, "dolly"), b: ("los", False, "view_angle")}]

    def test_unresolvable_plotter_logs_and_is_skipped(self) -> None:
        graph, (a, b, _c) = _graph()
        vp_a = _Viewport()
        logged: list[tuple[str, str]] = []
        tab = _Tab()
        restore_viewport_cameras(
            _ctrl({a: vp_a}, graph),
            tab,
            [self._entry(b, 5.0), self._entry(a, 7.0)],
            log=lambda level, msg: logged.append((level, msg)),
        )
        assert vp_a.plotter.camera.position == (7.0, 0.0, 0.0)
        assert len(logged) == 1
        assert logged[0][0] == "warning" and str(b) in logged[0][1]

    def test_skip_path_logs_through_a_real_terminal_model(self) -> None:
        from _pva.models.terminal import LogRecord, TerminalModel

        graph, (a, b, _c) = _graph()
        terminal = TerminalModel()
        restore_viewport_cameras(
            _ctrl({_c: _Viewport()}, graph),
            _Tab(),
            [self._entry(b, 5.0)],
            log=lambda level, msg: terminal.append(LogRecord(level, None, "session", msg)),
        )
        (record,) = terminal.records()
        assert record.severity == "warning"
        assert str(b) in record.message

    def test_no_log_callable_is_fine(self) -> None:
        graph, (a, *_rest) = _graph()
        restore_viewport_cameras(_ctrl({}, graph), _Tab(), [self._entry(a, 1.0)])
