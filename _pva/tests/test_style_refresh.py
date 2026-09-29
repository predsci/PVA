"""Tests for _pva/views/style_refresh.py: applying a Style-page edit to
the already-built main window without a restart.

Pyvista-free (stub ``PrimitiveNode``/``FunctionNode`` subclasses,
mirroring ``test_canvas_background.py``) -- constructs a real
``GraphView``/``GraphScene`` pair, never ``_pva.app``.
"""

from __future__ import annotations

from types import SimpleNamespace

from _pva.base import Graph
from _pva.base.nodes.abc import FunctionNode, Kind, Port, PrimitiveNode
from _pva.models.graph import GraphModel
from _pva.views import style
from _pva.views.canvas.scene import GraphScene, GraphView
from _pva.views.style_refresh import refresh_plotter_theme, refresh_style


class _Number(PrimitiveNode):
    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


class _Sink(FunctionNode):
    def declare_ports(self):
        return (Port("x", (Kind("primitive"),)),)

    def output_kind(self) -> Kind | None:
        return None

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


def _connected_view() -> tuple[GraphModel, GraphScene, GraphView]:
    gmodel = GraphModel(Graph())
    src = gmodel.add_node(_Number())
    dst = gmodel.add_node(_Sink())
    gmodel.connect(src, dst, "x")
    scene = GraphScene(gmodel)
    view = GraphView(scene)
    return gmodel, scene, view


class TestRefreshStyleOnAStub:
    def test_bare_object_does_nothing_and_raises_nothing(self, applied_chrome):
        refresh_style(object())

    def test_namespace_with_none_attrs_does_nothing_and_raises_nothing(
        self, applied_chrome
    ):
        refresh_style(
            SimpleNamespace(graph_view=None, scene=None, pane_docks=None, viewport=None)
        )


class TestRefreshStyleOnARealView:
    def test_edge_pen_width_updates_after_a_commit(self, applied_chrome, restore_style):
        _gmodel, scene, view = _connected_view()
        (edge_item,) = scene._edge_items.values()
        before = edge_item.pen().widthF()

        style.EDGE_STYLES["data_width"] = before + 7.0
        window = SimpleNamespace(
            graph_view=view, scene=scene, pane_docks=None, viewport=None
        )
        refresh_style(window)

        assert edge_item.pen().widthF() == before + 7.0

    def test_view_background_brush_updates_after_a_commit(
        self, applied_chrome, restore_style
    ):
        from PySide6.QtGui import QColor

        _gmodel, scene, view = _connected_view()
        window = SimpleNamespace(
            graph_view=view, scene=scene, pane_docks=None, viewport=None
        )

        style.CANVAS_COLORS["background"] = "#123456"
        refresh_style(window)

        assert view.backgroundBrush().color().name() == QColor("#123456").name()

    def test_missing_optional_attrs_are_tolerated(self, applied_chrome, restore_style):
        _gmodel, scene, view = _connected_view()
        # No pane_docks / viewport attributes at all (not even None).
        window = SimpleNamespace(graph_view=view, scene=scene)
        refresh_style(window)

    def test_extra_viewport_background_is_refreshed(self, applied_chrome, restore_style):
        """Every extra Plotter's viewport (``window.core.viewport_ctrl.
        viewports``) gets ``set_background(None)`` too, not just the
        fixed main one."""
        calls: list[object] = []

        class _Recorder:
            def set_background(self, color) -> None:
                calls.append(color)

        window = SimpleNamespace(
            graph_view=None,
            scene=None,
            pane_docks=None,
            viewport=None,
            core=SimpleNamespace(
                viewport_ctrl=SimpleNamespace(viewports={1: _Recorder(), 2: _Recorder()})
            ),
        )
        refresh_style(window)

        assert calls == [None, None]

    def test_viewport_host_refresh_style_is_called(self, applied_chrome, restore_style):
        """``window.viewport_host.refresh_style()`` is called,
        mirroring ``window.pane_docks.refresh_style()``."""
        calls: list[str] = []

        class _RecorderHost:
            def refresh_style(self) -> None:
                calls.append("refresh")

        window = SimpleNamespace(
            graph_view=None,
            scene=None,
            pane_docks=None,
            viewport=None,
            viewport_host=_RecorderHost(),
        )
        refresh_style(window)

        assert calls == ["refresh"]


class TestRefreshPlotterTheme:
    def test_bare_object_does_nothing_and_raises_nothing(self):
        refresh_plotter_theme(object())

    def test_pushes_and_rerenders(self):
        """Pushes into the main viewport and every extra viewport,
        then re-renders once -- a bare ``SimpleNamespace()`` window
        must never raise."""
        applies: list[str] = []

        class _Recorder:
            def __init__(self, name: str) -> None:
                self._name = name

            def apply_theme(self) -> None:
                applies.append(self._name)

        rerender_calls: list[bool] = []
        window = SimpleNamespace(
            viewport=_Recorder("main"),
            core=SimpleNamespace(
                viewport_ctrl=SimpleNamespace(
                    viewports={1: _Recorder("extra1"), 2: _Recorder("extra2")},
                    rerender_all=lambda: rerender_calls.append(True),
                )
            ),
        )

        refresh_plotter_theme(window)

        assert applies == ["main", "extra1", "extra2"]
        assert rerender_calls == [True]

    def test_no_core_or_viewport_ctrl_does_not_raise(self):
        refresh_plotter_theme(SimpleNamespace())
