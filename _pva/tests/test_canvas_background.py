"""Tests for the canvas background dot grid (``GraphView.
drawBackground``) and the painted-card-shadow bounding-rect margin
on every card item -- ``NodeItem`` / ``PlotterItem`` /
``GroupCardItem`` / ``GroupBoxItem``.

Deliberately avoids importing ``_pva.base.nodes.{constructors,
functions, generators, materializers, primitives, snapshot}`` (which
populate ``NODE_REGISTRY`` and pull in pyvista transitively) -- stub
``PrimitiveNode``/``FunctionNode`` subclasses and the pyvista-free
``XYZPlotterNode`` keep this module safe under the ungated
``offscreen_qapp`` fixture (mirrors the construction pattern already
used by ``test_canvas.py``'s ``TestEdgesByNodeIndex``/``TestPlotterItem``,
which need the gated ``qapp`` fixture only because their *file* also
imports the NODE_REGISTRY-populating modules at module level).
"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import (
    QGraphicsScene,
    QGraphicsSceneMouseEvent,
    QStyleOptionGraphicsItem,
)

from _pva.base import Graph
from _pva.base.nodes.abc import FunctionNode, Kind, Port, PrimitiveNode
from _pva.base.nodes.plotter import XYZPlotterNode
from _pva.models.graph import GraphModel
from _pva.models.payload import ComponentSummary, PayloadSummary
from _pva.views import style
from _pva.views.canvas.card_layout import side_normal
from _pva.views.canvas.group_item import GroupBoxItem, GroupCardItem
from _pva.views.canvas.node_item import NodeItem
from _pva.views.canvas.plotter_item import PlotterItem, frame_caption
from _pva.views.canvas.scene import GraphView


class _Number(PrimitiveNode):
    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


def _make_node_item() -> NodeItem:
    """A bare ``NodeItem`` over a fresh ``_Number`` node, pinned at the
    scene origin (``setPos(0, 0)``) so its local and scene coordinates
    coincide -- convenient for the pixel-probing render tests below."""
    gmodel = GraphModel(Graph())
    nid = gmodel.add_node(_Number())
    item = NodeItem(gmodel.node_model(nid))
    item.setPos(0.0, 0.0)
    return item


class _ThreeInputs(FunctionNode):
    """Three declared input ports plus a primitive output -- enough
    port count for the port-side placement tests below (``TestPortSides``)."""

    def declare_ports(self):
        return (
            Port("a", (Kind("primitive"),)),
            Port("b", (Kind("primitive"),)),
            Port("c", (Kind("primitive"),)),
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


def _item_for(node) -> NodeItem:
    """A bare ``NodeItem`` over ``node``, pinned at the scene origin.

    Stashes the owning ``GraphModel`` on the item -- without a live
    Python reference, it (and the ``NodeModel`` it parents) is freed
    as soon as this function returns, and a later ``item.model.
    set_port_sides(...)`` hits a deleted-C++-object ``RuntimeError``.
    """
    gmodel = GraphModel(Graph())
    nid = gmodel.add_node(node)
    item = NodeItem(gmodel.node_model(nid))
    item.setPos(0.0, 0.0)
    item._test_gmodel = gmodel  # keep-alive only; not read back
    return item


#: A minimal, pyvista-free grid payload -- enough to make a node
#: expandable (``TestToggleStrip``) without importing the
#: NODE_REGISTRY-populating modules this file deliberately avoids.
_SUMMARY = PayloadSummary(
    kind="grid",
    caption="grid · scalar",
    components=(ComponentSummary("a", "value", (2,), "float64", ""),),
)

#: A three-component payload -- for the ``_on_port_sides``/component-box
#: regression test below (``TestPortSides.
#: test_port_side_change_re_places_component_boxes``).
_MULTI_SUMMARY = PayloadSummary(
    kind="grid",
    caption="grid · vector",
    components=(
        ComponentSummary("a", "value", (2,), "float64", ""),
        ComponentSummary("b", "value", (2,), "float64", ""),
        ComponentSummary("c", "value", (2,), "float64", ""),
    ),
)


def _render_view(view: GraphView, size: int = 200) -> QImage:
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(QColor(style.CANVAS_COLORS["background"]))
    painter = QPainter(image)
    try:
        view.render(painter)
    finally:
        painter.end()
    return image


def _has_pixel(image: QImage, color_name: str) -> bool:
    for x in range(image.width()):
        for y in range(image.height()):
            if image.pixelColor(x, y).name() == color_name:
                return True
    return False


class TestDrawBackgroundGrid:
    def test_grid_dot_pixel_present_when_shown(self, offscreen_qapp, restore_style):
        style.APP["show_grid"] = True
        scene = QGraphicsScene(0, 0, 400, 400)
        view = GraphView(scene)
        view.resize(200, 200)
        view.centerOn(100, 100)
        image = _render_view(view)
        grid_dot = QColor(style.CANVAS_COLORS["grid_dot"]).name()
        assert _has_pixel(image, grid_dot)

    def test_no_grid_dot_pixel_when_hidden(self, offscreen_qapp, restore_style):
        style.APP["show_grid"] = False
        scene = QGraphicsScene(0, 0, 400, 400)
        view = GraphView(scene)
        view.resize(200, 200)
        view.centerOn(100, 100)
        image = _render_view(view)
        grid_dot = QColor(style.CANVAS_COLORS["grid_dot"]).name()
        assert not _has_pixel(image, grid_dot)


class TestBoundingRectIncludesShadowMargin:
    def test_node_item(self, offscreen_qapp):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Number())
        item = NodeItem(gmodel.node_model(nid))
        halo = max(float(style.METRICS["bound_halo"]), style.shadow_margin())
        card = item._card_rect()
        expected = card.adjusted(-halo, -halo, halo, halo)
        bound = item.boundingRect()
        assert bound.left() <= expected.left() + 1e-6
        assert bound.top() <= expected.top() + 1e-6
        assert bound.right() >= expected.right() - 1e-6
        assert bound.bottom() >= expected.bottom() - 1e-6

    def test_plotter_item(self, offscreen_qapp):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(XYZPlotterNode())
        item = PlotterItem(gmodel.node_model(nid))
        halo = max(float(style.METRICS["bound_halo"]), style.shadow_margin())
        circle = item._circle_rect()
        expected = circle.adjusted(-halo, -halo, halo, halo)
        bound = item.boundingRect()
        assert bound.left() <= expected.left() + 1e-6
        assert bound.top() <= expected.top() + 1e-6
        assert bound.right() >= expected.right() - 1e-6
        assert bound.bottom() >= expected.bottom() - 1e-6

    def _grouped_scene(self):
        from _pva.views.canvas.scene import GraphScene

        gmodel = GraphModel(Graph())
        a = gmodel.add_node(_Number())
        b = gmodel.add_node(_Number())
        gmodel.node_model(b).set_position(300.0, 0.0)
        scene = GraphScene(gmodel)
        return scene, gmodel, a, b

    def test_group_card_item(self, offscreen_qapp):
        scene, gmodel, a, b = self._grouped_scene()
        gid = gmodel.add_group("G", [a, b], collapsed=True)
        card = scene.group_card(gid)
        assert isinstance(card, GroupCardItem)
        halo = max(float(style.METRICS["bound_halo"]), style.shadow_margin())
        rect = card._card_rect()
        expected = rect.adjusted(-halo, -halo, halo, halo)
        bound = card.boundingRect()
        assert bound.left() <= expected.left() + 1e-6
        assert bound.top() <= expected.top() + 1e-6
        assert bound.right() >= expected.right() - 1e-6
        assert bound.bottom() >= expected.bottom() - 1e-6

    def test_group_box_item(self, offscreen_qapp):
        scene, gmodel, a, b = self._grouped_scene()
        gid = gmodel.add_group("G", [a, b], collapsed=False)
        box = scene.group_box(gid)
        assert isinstance(box, GroupBoxItem)
        halo = style.shadow_margin()
        _, _, w, h = box._frame
        frame = QRectF(0, 0, w, h)
        expected = frame.adjusted(-halo, -halo, halo, halo)
        bound = box.boundingRect()
        assert bound.left() <= expected.left() + 1e-6
        assert bound.top() <= expected.top() + 1e-6
        assert bound.right() >= expected.right() - 1e-6
        assert bound.bottom() >= expected.bottom() - 1e-6


class TestShapeExcludesShadowHalo:
    """``boundingRect()`` grew to the painted shadow's margin, but
    hit-testing and rubber-band selection (``QGraphicsView``'s
    ``ContainsItemShape`` mode) both go through ``shape()``, which Qt
    derives from ``boundingRect()`` by default -- without an explicit
    override, a press well outside the card (but inside its shadow
    halo) now hits/selects it. ``shape()`` must stay at the
    pre-shadow geometry: the card rect (or circle, or frame) grown by
    ``bound_halo`` only.
    """

    def test_node_item_shape_excludes_the_shadow_halo(self, offscreen_qapp):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(_Number())
        item = NodeItem(gmodel.node_model(nid))
        scene = QGraphicsScene()
        scene.addItem(item)
        h = item._height()

        # Well inside the painted-shadow halo but outside bound_halo:
        # must not be part of the item's hit-testing shape.
        outside = QPointF(-style.shadow_margin() + 1.0, h / 2.0)
        assert item not in scene.items(outside)
        inside = QPointF(1.0, h / 2.0)
        assert item in scene.items(inside)

        bound_halo = float(style.METRICS["bound_halo"])
        expected = item._card_rect().adjusted(
            -bound_halo, -bound_halo, bound_halo, bound_halo
        )
        shape_bound = item.shape().boundingRect()
        assert shape_bound.left() == pytest.approx(expected.left())
        assert shape_bound.top() == pytest.approx(expected.top())
        assert shape_bound.right() == pytest.approx(expected.right())
        assert shape_bound.bottom() == pytest.approx(expected.bottom())

    def test_plotter_item_shape_excludes_the_shadow_halo(self, offscreen_qapp):
        gmodel = GraphModel(Graph())
        nid = gmodel.add_node(XYZPlotterNode())
        item = PlotterItem(gmodel.node_model(nid))
        bound_halo = float(style.METRICS["bound_halo"])
        expected = item._circle_rect().adjusted(
            -bound_halo, -bound_halo, bound_halo, bound_halo
        )
        shape_bound = item.shape().boundingRect()
        assert shape_bound.left() == pytest.approx(expected.left())
        assert shape_bound.top() == pytest.approx(expected.top())
        assert shape_bound.right() == pytest.approx(expected.right())
        assert shape_bound.bottom() == pytest.approx(expected.bottom())

    def test_group_card_item_shape_excludes_the_shadow_halo(self, offscreen_qapp):
        from _pva.views.canvas.scene import GraphScene

        gmodel = GraphModel(Graph())
        a = gmodel.add_node(_Number())
        b = gmodel.add_node(_Number())
        gmodel.node_model(b).set_position(300.0, 0.0)
        scene = GraphScene(gmodel)
        gid = gmodel.add_group("G", [a, b], collapsed=True)
        card = scene.group_card(gid)
        assert isinstance(card, GroupCardItem)

        bound_halo = float(style.METRICS["bound_halo"])
        expected = card._card_rect().adjusted(
            -bound_halo, -bound_halo, bound_halo, bound_halo
        )
        shape_bound = card.shape().boundingRect()
        assert shape_bound.left() == pytest.approx(expected.left())
        assert shape_bound.top() == pytest.approx(expected.top())
        assert shape_bound.right() == pytest.approx(expected.right())
        assert shape_bound.bottom() == pytest.approx(expected.bottom())

    def test_group_box_item_shape_excludes_the_shadow_halo(self, offscreen_qapp):
        from _pva.views.canvas.scene import GraphScene

        gmodel = GraphModel(Graph())
        a = gmodel.add_node(_Number())
        b = gmodel.add_node(_Number())
        gmodel.node_model(b).set_position(300.0, 0.0)
        scene = GraphScene(gmodel)
        gid = gmodel.add_group("G", [a, b], collapsed=False)
        box = scene.group_box(gid)
        assert isinstance(box, GroupBoxItem)

        bound_halo = float(style.METRICS["bound_halo"])
        _, _, w, h = box._frame
        expected = QRectF(0.0, 0.0, w, h).adjusted(
            -bound_halo, -bound_halo, bound_halo, bound_halo
        )
        shape_bound = box.shape().boundingRect()
        assert shape_bound.left() == pytest.approx(expected.left())
        assert shape_bound.top() == pytest.approx(expected.top())
        assert shape_bound.right() == pytest.approx(expected.right())
        assert shape_bound.bottom() == pytest.approx(expected.bottom())


class TestToggleStrip:
    """The chevron toggle strip sits directly below the
    port body, above the payload box, and its height is always
    reserved so a payload's arrival never resizes a collapsed card
    (only the chevron glyph appears/disappears -- ``test_canvas.py``'s
    gated ``TestToggleChevron`` covers the same geometry through the
    ``qapp`` fixture; these run by default under ``offscreen_qapp``)."""

    def test_strip_sits_below_the_body_for_any_node(self, offscreen_qapp):
        for with_payload in (False, True):
            item = _make_node_item()
            if with_payload:
                item.set_payload(_SUMMARY)
            strip = item._toggle_rect()
            assert strip.top() == pytest.approx(
                style.METRICS["title_h"] + item._body_h()
            )
            assert strip.width() == pytest.approx(style.METRICS["node_width"])
            assert strip.height() == pytest.approx(style.METRICS["toggle_h"])

    def test_payload_arrival_keeps_collapsed_height(self, offscreen_qapp):
        item = _make_node_item()
        before = item._height()
        item.set_payload(_SUMMARY)
        after = item._height()
        assert after == pytest.approx(before)

    def test_expanded_box_starts_below_the_strip(self, offscreen_qapp):
        item = _make_node_item()
        item.set_payload(_SUMMARY)
        item.set_expanded(True)
        strip = item._toggle_rect()
        box = item._payload_box_rect()
        assert box.top() == pytest.approx(strip.bottom() + style.METRICS["payload_gap"])

    def test_chevron_centred_in_the_strip_and_uses_metric_size(self, offscreen_qapp):
        item = _make_node_item()
        item.set_payload(_SUMMARY)
        strip = item._toggle_rect()
        chevron = item._chevron_rect()
        assert chevron.center().x() == pytest.approx(strip.center().x())
        assert chevron.center().y() == pytest.approx(strip.center().y())
        assert chevron.width() == pytest.approx(style.METRICS["chevron_size"])
        assert chevron.height() == pytest.approx(style.METRICS["chevron_size"])

    def test_press_in_empty_strip_does_not_toggle(self, offscreen_qapp):
        # Without a payload, neither of NodeItem.mousePressEvent's own
        # branches (cache toggle, toggle strip) matches the empty strip,
        # so the press falls through to QGraphicsItem's real base
        # implementation -- unlike the accept-and-return paths
        # test_canvas.py's duck-typed ``_FakeMouseEvent`` covers, this
        # needs a genuine ``QGraphicsSceneMouseEvent``.  ``expanded is
        # False`` alone would be a tautology (``set_expanded`` already
        # forces ``False`` without a payload regardless of the guard),
        # so what actually discriminates the ``self._payload is not
        # None`` guard is whether the press reaches that base class at
        # all -- verified empirically (guard temporarily removed, see
        # the task's own report): ``event.isAccepted()`` turns out to
        # be ``True`` either way (a ``QGraphicsSceneMouseEvent`` starts
        # pre-accepted, and the guarded branch's own explicit
        # ``event.accept()`` doesn't change that), so it does not
        # discriminate and is deliberately not asserted here; the base
        # class *does* select the (movable/selectable) card, which the
        # guarded early-return leaves untouched -- ``isSelected()`` is
        # the one signal that actually flips.
        item = _make_node_item()
        scene = QGraphicsScene()
        scene.addItem(item)
        strip = item._toggle_rect()
        assert item.isSelected() is False

        event = QGraphicsSceneMouseEvent(QEvent.Type.GraphicsSceneMousePress)
        event.setPos(strip.center())
        event.setScenePos(item.mapToScene(strip.center()))
        event.setButton(Qt.MouseButton.LeftButton)
        event.setButtons(Qt.MouseButton.LeftButton)
        item.mousePressEvent(event)

        assert item.expanded is False
        assert item.isSelected() is True


class TestPortSides:
    """Per-node port sides -- any of the four
    card edges, for either kind; a shared side orders inputs first, the
    output last; the port body grows to fit the busiest of left/right."""

    def test_top_inputs_sit_on_the_top_edge_centred(self, offscreen_qapp):
        item = _item_for(_ThreeInputs())
        item.model.set_port_sides("top", "right")
        xs = []
        for dot in item.in_ports.values():
            assert dot.y() == pytest.approx(0.0)
            xs.append(dot.x())
        assert sum(xs) / len(xs) == pytest.approx(style.METRICS["node_width"] / 2)

    def test_bottom_output_sits_on_the_bottom_edge_and_tracks_expansion(
        self, offscreen_qapp
    ):
        item = _item_for(_ThreeInputs())
        item.model.set_port_sides("left", "bottom")
        assert item.out_port.x() == pytest.approx(style.METRICS["node_width"] / 2)
        assert item.out_port.y() == pytest.approx(item._height())
        before_y = item.out_port.y()
        item.set_payload(_SUMMARY)
        item.set_expanded(True)
        assert item.out_port.y() == pytest.approx(item._height())
        assert item.out_port.y() > before_y

    def test_body_h_is_min_when_everything_is_on_top_or_bottom(self, offscreen_qapp):
        item = _item_for(_ThreeInputs())
        item.model.set_port_sides("top", "bottom")
        assert item._body_h() == pytest.approx(style.METRICS["body_min_h"])

    def test_shared_left_side_orders_inputs_first_output_last(self, offscreen_qapp):
        item = _item_for(_ThreeInputs())
        item.model.set_port_sides("left", "left")
        ys = [dot.y() for dot in item.in_ports.values()] + [item.out_port.y()]
        assert ys == sorted(ys)
        assert item.out_port.y() == ys[-1]

    def test_shared_top_side_orders_inputs_first_output_last(self, offscreen_qapp):
        item = _item_for(_ThreeInputs())
        item.model.set_port_sides("top", "top")
        xs = [dot.x() for dot in item.in_ports.values()] + [item.out_port.x()]
        assert xs == sorted(xs)
        assert item.out_port.x() == xs[-1]

    def test_body_h_grows_when_the_output_shares_the_busy_side(self, offscreen_qapp):
        item = _item_for(_ThreeInputs())
        item.model.set_port_sides("left", "right")
        baseline = item._body_h()
        item.model.set_port_sides("left", "left")
        assert item._body_h() > baseline

    def test_set_port_sides_re_places_dots_and_emits_moved(self, offscreen_qapp):
        item = _item_for(_ThreeInputs())
        scene = QGraphicsScene()
        scene.addItem(item)
        received: list[int] = []
        item.moved.connect(received.append)
        old_input_ys = [dot.y() for dot in item.in_ports.values()]
        old_out_pos = (item.out_port.x(), item.out_port.y())

        item.model.set_port_sides("top", "bottom")

        new_input_ys = [dot.y() for dot in item.in_ports.values()]
        assert new_input_ys != old_input_ys
        assert (item.out_port.x(), item.out_port.y()) != old_out_pos
        assert received == [item.node_id]

    def test_normals_match_side_normal(self, offscreen_qapp):
        item = _item_for(_ThreeInputs())
        item.model.set_port_sides("top", "bottom")
        n_in = item.input_normal("a")
        n_out = item.output_normal()
        assert (n_in.x(), n_in.y()) == side_normal("top")
        assert (n_out.x(), n_out.y()) == side_normal("bottom")

    def test_one_input_on_top_keeps_the_others_on_the_left(self, offscreen_qapp):
        item = _item_for(_ThreeInputs())
        item.model.set_port_side("b", "top")
        assert item.in_ports["b"].y() == pytest.approx(0.0)
        assert item.in_ports["b"].x() == pytest.approx(style.METRICS["node_width"] / 2)
        assert item.in_ports["a"].x() == pytest.approx(0.0)
        assert item.in_ports["c"].x() == pytest.approx(0.0)
        assert item.in_ports["a"].y() < item.in_ports["c"].y()

    def test_input_normal_follows_each_ports_effective_side(self, offscreen_qapp):
        item = _item_for(_ThreeInputs())
        item.model.set_port_side("b", "bottom")
        for name, side in (("a", "left"), ("b", "bottom"), ("c", "left")):
            n = item.input_normal(name)
            assert (n.x(), n.y()) == side_normal(side)

    def test_body_height_follows_the_busiest_side(self, offscreen_qapp):
        item = _item_for(_ThreeInputs())
        item.model.set_port_sides("left", "right")
        assert item._busiest_side_count() == 3
        item.model.set_port_side("a", "top")
        item.model.set_port_side("b", "right")
        # left: c; right: b + output; top: a
        assert item._busiest_side_count() == 2
        assert item._body_h() == pytest.approx(
            max(style.METRICS["body_min_h"], 2 * style.METRICS["port_slot"])
        )

    def test_bulk_set_port_sides_clears_the_override(self, offscreen_qapp):
        item = _item_for(_ThreeInputs())
        item.model.set_port_side("b", "top")
        item.model.set_port_sides("left", "right")
        assert item.model.port_sides == {}
        assert item.in_ports["b"].x() == pytest.approx(0.0)
        n = item.input_normal("b")
        assert (n.x(), n.y()) == side_normal("left")

    def test_input_anchor_fallback_uses_the_effective_side(self, offscreen_qapp):
        item = _item_for(_ThreeInputs())
        item.model.set_port_side("b", "top")
        anchor = item.input_anchor("missing")  # not drawn: role default side
        assert anchor.x() == pytest.approx(0.0)

    def test_port_dot_selection_ring_state(self, offscreen_qapp):
        item = _item_for(_ThreeInputs())
        dot = item.in_ports["a"]
        assert dot.selected is False
        dot.set_selected(True)
        assert dot.selected is True
        dot.set_selected(False)
        assert dot.selected is False

    def test_port_side_change_re_places_component_boxes(self, offscreen_qapp):
        """A side change can shrink/grow
        ``_body_h()`` (and so ``_payload_box_rect()``) out from under
        an expanded node's component boxes -- ``_on_port_sides`` must
        rebuild them (``_rebuild_boxes``), not just re-place the port
        dots, or a box's children go stale relative to its (moved)
        rect and their edge anchors go stale with them."""
        item = _item_for(_ThreeInputs())
        item.set_payload(_MULTI_SUMMARY)
        item.set_expanded(True)
        before_anchors = {name: item.component_anchor(name) for name in item._boxes}
        assert len(before_anchors) == 3

        item.model.set_port_sides("top", "right")

        box_rect = item._payload_box_rect()
        assert item._boxes  # still rebuilt, not dropped
        for name, box in item._boxes.items():
            top = box.y()
            bottom = top + box.boundingRect().height()
            assert top >= box_rect.top() - 1e-6, (name, top, box_rect)
            assert bottom <= box_rect.bottom() + 1e-6, (name, bottom, box_rect)

        for name in before_anchors:
            after = item.component_anchor(name)
            assert (after.x(), after.y()) != (
                before_anchors[name].x(),
                before_anchors[name].y(),
            )


class TestPortDiamondPaint:
    """An output/component dot draws as a diamond (square rotated 45°),
    an input stays a circle -- painted at a pinned ``port_r`` of 10 and
    probed at offset (+7, +7) from center: |7| + |7| = 14 is outside
    the diamond's circumradius (``port_r * port_diamond_scale`` = 10 *
    1.25 = 12.5, by more than the outline pen's half-width) but
    ``sqrt(98)`` ≈ 9.9 is inside the circle's radius."""

    @staticmethod
    def _render(dot) -> QImage:
        size = 40
        origin = size // 2
        image = QImage(size, size, QImage.Format.Format_ARGB32)
        image.fill(QColor(style.CANVAS_COLORS["background"]))
        painter = QPainter(image)
        try:
            painter.translate(origin, origin)
            dot.paint(painter, QStyleOptionGraphicsItem())
        finally:
            painter.end()
        return image

    def test_input_probe_is_filled_output_probe_is_background(
        self, offscreen_qapp, restore_style
    ):
        style.METRICS["port_r"] = 10.0
        item = _item_for(_ThreeInputs())
        input_dot = next(iter(item.in_ports.values()))
        output_dot = item.out_port
        bg = QColor(style.CANVAS_COLORS["background"]).name()
        origin = 20

        circle_image = self._render(input_dot)
        assert circle_image.pixelColor(origin + 7, origin + 7).name() != bg

        diamond_image = self._render(output_dot)
        assert diamond_image.pixelColor(origin + 7, origin + 7).name() == bg


class TestPlotterFrameCaption:
    """Both Plotter cards paint a frame caption beneath the title --
    "XYZ" on the Cartesian card and "RTP" on the raw ``(r, t, p)``
    one -- so the two read apart at a glance."""

    @pytest.mark.parametrize(
        ("type_name", "caption"), [("XYZ Plotter", "XYZ"), ("RTP Plotter", "RTP")]
    )
    def test_each_plotter_type_has_its_caption(self, type_name, caption):
        assert frame_caption(type_name) == caption

    def test_unknown_type_has_none(self):
        assert frame_caption("Something Else") is None
