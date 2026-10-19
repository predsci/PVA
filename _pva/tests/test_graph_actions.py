"""Tests for ``views/graph_actions.py``'s ``_node_size``/``_group_size``.

Deliberately avoids ``NODE_REGISTRY`` (a plain ``PrimitiveNode`` test
double is enough for a card's geometry) so this module stays safe
under the ungated ``offscreen_qapp`` fixture, mirroring
``test_canvas_navigation.py``/``test_canvas_tab.py``.
"""

from __future__ import annotations

from _pva.base import Graph
from _pva.base.nodes.abc import Kind, PrimitiveNode
from _pva.models.graph import GraphModel
from _pva.views.canvas.scene import GraphScene
from _pva.views.graph_actions import _group_size, _node_size, select_by_state
from _pva.views.style import METRICS


class _Bare(PrimitiveNode):
    """No ports, no payload -- the plain title/toggle-strip card:
    height = title_h + body_min_h + toggle_h = 26 + 28 + 16 = 70 with
    the shipped stylesheet defaults."""

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


class TestNodeSize:
    def test_matches_the_card_layout_size_exactly(self, offscreen_qapp) -> None:
        model = GraphModel(Graph())
        model.subscribe()
        node_id = model.add_node(_Bare())
        scene = GraphScene(model)

        assert _node_size(scene, node_id) == (192.0, 70.0)

    def test_matches_an_independent_shape_based_measurement(
        self, offscreen_qapp
    ) -> None:
        # shape() grows the card rect by bound_halo *alone* (never the
        # painted shadow's extra margin) -- an independent path to the
        # same "true" card size, uncoupled from _node_size's own
        # max(bound_halo, shadow_margin()) formula.
        model = GraphModel(Graph())
        model.subscribe()
        node_id = model.add_node(_Bare())
        scene = GraphScene(model)
        item = scene.node_item(node_id)
        halo = float(METRICS["bound_halo"])
        shape_rect = item.shape().boundingRect()
        expected = (shape_rect.width() - 2 * halo, shape_rect.height() - 2 * halo)

        assert _node_size(scene, node_id) == expected

    def test_missing_node_item_is_zero(self, offscreen_qapp) -> None:
        model = GraphModel(Graph())
        model.subscribe()
        scene = GraphScene(model)
        assert _node_size(scene, 999_999) == (0.0, 0.0)


class TestGroupSize:
    def test_expanded_box_matches_the_frame_layout_size_exactly(
        self, offscreen_qapp
    ) -> None:
        # One bare 192x70 member: the expanded frame pads group_pad on
        # every side plus a title band, working out to exactly
        # 256x160 with the shipped stylesheet defaults (the frame wraps
        # the member's bounding rect, whose halo is shadow_margin's
        # 16.0, the glow radius) -- pinned here since a prior formula
        # silently returned a much larger size (subtracting bound_halo
        # alone, 2.0, rather than the full shadow margin).
        model = GraphModel(Graph())
        model.subscribe()
        node_id = model.add_node(_Bare())
        model.node_model(node_id).set_position(0.0, 0.0)
        scene = GraphScene(model)
        group_id = model.add_group("G", [node_id], collapsed=False)

        assert _group_size(scene, group_id) == (256.0, 160.0)

    def test_collapsed_card_missing_group_is_zero(self, offscreen_qapp) -> None:
        model = GraphModel(Graph())
        model.subscribe()
        scene = GraphScene(model)
        assert _group_size(scene, 999_999) == (0.0, 0.0)


class _FakeNodeModel:
    def __init__(self, node_id: int, badge: str = "clean", has_cache: bool = False):
        self.node_id = node_id
        self.badge = badge
        self.has_cache = has_cache


class _FakeGraphModel:
    def __init__(self, models) -> None:
        self._models = tuple(models)
        self.selection: tuple[int, ...] = ()
        self.deselects = 0

    def node_models(self):
        return self._models

    def select_many(self, ids) -> None:
        self.selection = tuple(ids)

    def deselect(self) -> None:
        self.deselects += 1
        self.selection = ()


class _FakeWindow:
    def __init__(self, models) -> None:
        self.core = type("Core", (), {})()
        self.core.graph_model = _FakeGraphModel(models)


class TestSelectByState:
    def _window(self) -> _FakeWindow:
        return _FakeWindow(
            [
                _FakeNodeModel(1, "clean", has_cache=True),
                _FakeNodeModel(2, "dirty"),
                _FakeNodeModel(3, "pending"),
                _FakeNodeModel(4, "evaluating", has_cache=True),
                _FakeNodeModel(5, "error"),
                _FakeNodeModel(6, "clean"),
            ]
        )

    def test_stale(self) -> None:
        window = self._window()
        select_by_state(window, "select_stale")
        assert window.core.graph_model.selection == (2, 3, 4)

    def test_cached(self) -> None:
        window = self._window()
        select_by_state(window, "select_cached")
        assert window.core.graph_model.selection == (1, 4)

    def test_evaluating(self) -> None:
        window = self._window()
        select_by_state(window, "select_evaluating")
        assert window.core.graph_model.selection == (3, 4)

    def test_errors(self) -> None:
        window = self._window()
        select_by_state(window, "select_errors")
        assert window.core.graph_model.selection == (5,)

    def test_empty_match_clears_the_selection(self) -> None:
        window = _FakeWindow([_FakeNodeModel(1, "clean")])
        window.core.graph_model.selection = (1,)
        select_by_state(window, "select_errors")
        assert window.core.graph_model.selection == ()

    def test_real_model_empty_match_deselects(self) -> None:
        model = GraphModel(Graph())
        model.subscribe()
        node_id = model.add_node(_Bare())
        model.select(node_id)
        window = type("W", (), {})()
        window.core = type("Core", (), {})()
        window.core.graph_model = model
        select_by_state(window, "select_errors")
        assert model.selection == ()
