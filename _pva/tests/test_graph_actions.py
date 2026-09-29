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
from _pva.views.graph_actions import _group_size, _node_size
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

        assert _node_size(scene, node_id) == (180.0, 70.0)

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
        # One bare 180x70 member: the expanded frame pads group_pad on
        # every side plus a title band, working out to exactly
        # 242x158 with the shipped stylesheet defaults -- pinned here
        # since a prior formula silently returned 268x184 instead
        # (subtracting bound_halo alone, 2.0, rather than
        # shadow_margin's 15.0).
        model = GraphModel(Graph())
        model.subscribe()
        node_id = model.add_node(_Bare())
        model.node_model(node_id).set_position(0.0, 0.0)
        scene = GraphScene(model)
        group_id = model.add_group("G", [node_id], collapsed=False)

        assert _group_size(scene, group_id) == (242.0, 158.0)

    def test_collapsed_card_missing_group_is_zero(self, offscreen_qapp) -> None:
        model = GraphModel(Graph())
        model.subscribe()
        scene = GraphScene(model)
        assert _group_size(scene, 999_999) == (0.0, 0.0)
