"""Tests for ``views/canvas/card_layout.py``: the pure node-card
vertical layout (title band / port body / toggle chevron strip /
nested payload box) -- headless, no ``QGraphicsItem`` involved.
"""

from __future__ import annotations

import pytest

from _pva.views import style
from _pva.views.canvas.card_layout import (
    CardLayout,
    body_height,
    card_layout,
    component_offset,
    elbow_points,
    payload_box_height,
    port_positions,
    side_normal,
)

#: A plain-dict snapshot of the shipped metrics -- proves the module
#: needs nothing but a ``Mapping``, not the live (possibly stylesheet-
#: overridden) ``style.METRICS`` object itself.
_M = dict(style.METRICS)


class TestBodyHeight:
    def test_floors_at_body_min_h(self):
        assert body_height(0, _M) == _M["body_min_h"]
        assert body_height(1, _M) == _M["body_min_h"]

    def test_grows_with_port_count(self):
        assert body_height(5, _M) == pytest.approx(5 * _M["port_slot"])


class TestPayloadBoxHeight:
    def test_primitive_box_height_has_no_component_rows(self):
        # A primitive payload has no addressable components -- the box
        # is just the header line, inset top and bottom.
        expected = 2 * _M["payload_inset"] + _M["payload_header_h"]
        assert payload_box_height(0, _M) == pytest.approx(expected)

    def test_grows_by_one_component_step_per_row(self):
        step = _M["component_h"] + _M["component_gap"]
        h0 = payload_box_height(0, _M)
        h3 = payload_box_height(3, _M)
        assert h3 == pytest.approx(h0 + 3 * step)


class TestComponentOffset:
    def test_first_component_sits_below_the_header(self):
        assert component_offset(0, _M) == pytest.approx(_M["payload_header_h"])

    def test_later_components_step_by_component_plus_gap(self):
        step = _M["component_h"] + _M["component_gap"]
        assert component_offset(1, _M) == pytest.approx(_M["payload_header_h"] + step)
        assert component_offset(2, _M) == pytest.approx(
            _M["payload_header_h"] + 2 * step
        )


class TestCardLayoutNoPayload:
    def test_no_box_but_toggle_strip_reserved(self):
        layout = card_layout(2, 0, expanded=False, has_payload=False, metrics=_M)
        assert isinstance(layout, CardLayout)
        assert layout.box_h == 0.0
        assert layout.payload_gap == 0.0
        assert layout.toggle_h == _M["toggle_h"]
        assert layout.payload_area_h == 0.0

    def test_height_is_title_body_and_toggle(self):
        layout = card_layout(2, 0, expanded=False, has_payload=False, metrics=_M)
        assert layout.height == pytest.approx(
            _M["title_h"] + body_height(2, _M) + _M["toggle_h"]
        )

    def test_expanded_is_irrelevant_without_a_payload(self):
        # An expand request with nothing to show never draws a box --
        # NodeItem.set_expanded already guards this, but the pure
        # layout function must agree.
        collapsed = card_layout(2, 0, expanded=False, has_payload=False, metrics=_M)
        expanded = card_layout(2, 0, expanded=True, has_payload=False, metrics=_M)
        assert collapsed == expanded


class TestCardLayoutCollapsedWithPayload:
    def test_toggle_shows_but_box_does_not(self):
        layout = card_layout(1, 3, expanded=False, has_payload=True, metrics=_M)
        assert layout.box_h == 0.0
        assert layout.payload_gap == 0.0
        assert layout.toggle_h == _M["toggle_h"]

    def test_payload_does_not_change_collapsed_height(self):
        # The toggle strip is always reserved, so a collapsed node's
        # height never changes when a payload arrives -- only the
        # chevron glyph appears/disappears (NodeItem.paint).
        without_payload = card_layout(
            1, 0, expanded=False, has_payload=False, metrics=_M
        )
        with_payload = card_layout(1, 3, expanded=False, has_payload=True, metrics=_M)
        assert with_payload.height == pytest.approx(without_payload.height)


class TestCardLayoutExpandedWithComponents:
    def test_box_and_gap_and_toggle_all_present(self):
        layout = card_layout(1, 3, expanded=True, has_payload=True, metrics=_M)
        assert layout.box_h == pytest.approx(payload_box_height(3, _M))
        assert layout.payload_gap == pytest.approx(_M["payload_gap"])
        assert layout.toggle_h == pytest.approx(_M["toggle_h"])

    def test_toggle_top_sits_below_the_body(self):
        layout = card_layout(1, 3, expanded=True, has_payload=True, metrics=_M)
        assert layout.toggle_top == pytest.approx(_M["title_h"] + body_height(1, _M))

    def test_box_top_sits_below_the_toggle_strip_and_gap(self):
        layout = card_layout(1, 3, expanded=True, has_payload=True, metrics=_M)
        assert layout.box_top == pytest.approx(
            _M["title_h"] + body_height(1, _M) + _M["toggle_h"] + _M["payload_gap"]
        )

    def test_height_stacks_every_band(self):
        layout = card_layout(1, 3, expanded=True, has_payload=True, metrics=_M)
        assert layout.height == pytest.approx(
            _M["title_h"]
            + body_height(1, _M)
            + _M["toggle_h"]
            + 2 * _M["payload_gap"]
            + payload_box_height(3, _M)
        )

    def test_grows_with_more_components(self):
        small = card_layout(1, 1, expanded=True, has_payload=True, metrics=_M)
        big = card_layout(1, 5, expanded=True, has_payload=True, metrics=_M)
        assert big.height > small.height


class TestSideNormal:
    def test_all_four_sides(self):
        assert side_normal("left") == (-1.0, 0.0)
        assert side_normal("top") == (0.0, -1.0)
        assert side_normal("right") == (1.0, 0.0)
        assert side_normal("bottom") == (0.0, 1.0)

    def test_invalid_side_raises(self):
        with pytest.raises(ValueError):
            side_normal("diagonal")


class TestPortPositions:
    """Either port kind may sit on any of the
    four sides; a shared side orders inputs first, the output last."""

    def test_left_inputs_right_output_horizontal_n1(self):
        body_h = body_height(1, _M)
        card_h = _M["title_h"] + body_h + _M["toggle_h"]
        ins, out = port_positions(1, "left", "right", body_h, card_h, _M)
        assert ins == ((0.0, _M["title_h"] + body_h / 2),)
        assert out == (_M["node_width"], _M["title_h"] + body_h / 2)

    def test_left_inputs_right_output_horizontal_n3(self):
        body_h = body_height(3, _M)
        card_h = _M["title_h"] + body_h + _M["toggle_h"]
        ins, out = port_positions(3, "left", "right", body_h, card_h, _M)
        for i in range(3):
            expected_y = _M["title_h"] + _M["port_slot"] / 2 + i * _M["port_slot"]
            assert ins[i] == pytest.approx((0.0, expected_y))
        assert out == pytest.approx((_M["node_width"], _M["title_h"] + body_h / 2))

    def test_all_on_top_centred_with_output_last(self):
        body_h = body_height(0, _M)
        card_h = _M["title_h"] + body_h + _M["toggle_h"]
        ins, out = port_positions(3, "top", "top", body_h, card_h, _M)
        xs = [p[0] for p in ins] + [out[0]]
        ys = [p[1] for p in ins] + [out[1]]
        assert all(y == 0.0 for y in ys)
        assert xs == sorted(xs)
        assert out[0] == xs[-1]  # output last
        assert sum(xs) / len(xs) == pytest.approx(_M["node_width"] / 2)

    def test_all_on_left_output_last_and_body_grows(self):
        n_inputs = 3
        body_h = body_height(n_inputs + 1, _M)
        card_h = _M["title_h"] + body_h + _M["toggle_h"]
        ins, out = port_positions(n_inputs, "left", "left", body_h, card_h, _M)
        ys = [p[1] for p in ins] + [out[1]]
        assert ys == sorted(ys)
        assert out[1] == ys[-1]  # output is the last (bottom-most) slot
        # The four slots (3 inputs + the output) land on the busy-side
        # body's own per-slot formula, not merely a body_height() replay.
        expected_ys = [
            _M["title_h"] + _M["port_slot"] / 2 + i * _M["port_slot"]
            for i in range(n_inputs + 1)
        ]
        assert ys == pytest.approx(expected_ys)

    def test_inputs_top_output_left_sits_at_body_centre(self):
        body_h = body_height(0, _M)
        card_h = _M["title_h"] + body_h + _M["toggle_h"]
        _ins, out = port_positions(2, "top", "left", body_h, card_h, _M)
        assert out == pytest.approx((0.0, _M["title_h"] + body_h / 2))

    def test_twenty_port_top_spread_stays_within_the_card_width(self):
        body_h = body_height(0, _M)
        card_h = _M["title_h"] + body_h + _M["toggle_h"]
        ins, _out = port_positions(20, "top", "right", body_h, card_h, _M)
        xs = [p[0] for p in ins]
        assert min(xs) >= _M["pad"] - 1e-6
        assert max(xs) <= _M["node_width"] - _M["pad"] + 1e-6

    def test_invalid_side_raises(self):
        with pytest.raises(ValueError):
            port_positions(1, "diagonal", "right", 10.0, 50.0, _M)
        with pytest.raises(ValueError):
            port_positions(1, "left", "diagonal", 10.0, 50.0, _M)


class TestElbowPoints:
    """The angled (orthogonal) link style's pure-tuple
    waypoint geometry -- ``edge_item.elbow_path`` only turns this list
    into a ``QPainterPath``."""

    def test_both_horizontal(self):
        points = elbow_points((0.0, 0.0), (1.0, 0.0), (100.0, 50.0), (-1.0, 0.0), 10.0)
        assert points == [(0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (100.0, 50.0)]

    def test_both_vertical(self):
        points = elbow_points((0.0, 0.0), (0.0, 1.0), (50.0, 100.0), (0.0, -1.0), 10.0)
        assert points == [(0.0, 0.0), (0.0, 50.0), (50.0, 50.0), (50.0, 100.0)]

    def test_horizontal_then_vertical(self):
        points = elbow_points((0.0, 0.0), (1.0, 0.0), (50.0, 50.0), (0.0, -1.0), 10.0)
        assert points == [(0.0, 0.0), (50.0, 0.0), (50.0, 50.0)]

    def test_vertical_then_horizontal(self):
        points = elbow_points((0.0, 0.0), (0.0, 1.0), (50.0, 50.0), (1.0, 0.0), 10.0)
        assert points == [(0.0, 0.0), (0.0, 50.0), (50.0, 50.0)]

    def test_endpoints_always_the_first_and_last_point(self):
        p1, p2 = (0.0, 0.0), (73.0, 41.0)
        points = elbow_points(p1, (1.0, 0.0), p2, (-1.0, 0.0), 12.0)
        assert points[0] == p1
        assert points[-1] == p2

    def test_collinear_drop_rule_collapses_an_aligned_straight_route(self):
        # Both stubs and the mid-jog all sit on the same horizontal
        # line -- every interior waypoint is redundant.
        points = elbow_points((0.0, 0.0), (1.0, 0.0), (100.0, 0.0), (-1.0, 0.0), 10.0)
        assert points == [(0.0, 0.0), (100.0, 0.0)]
