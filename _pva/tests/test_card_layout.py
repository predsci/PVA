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
    grid_snap,
    elbow_route,
    insert_waypoint,
    interior_segments,
    payload_box_height,
    polyline_crosses,
    port_positions,
    port_positions_by_side,
    remove_waypoint,
    segments_intersect,
    shift_segment,
    side_normal,
    snap_point,
    snap_value,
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

    def test_all_on_top_centered_with_output_last(self):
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

    def test_inputs_top_output_left_sits_at_body_center(self):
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


class TestPortPositionsBySide:
    """The ordered-names-per-side form behind ``port_positions``."""

    @staticmethod
    def _heights(body_h):
        return _M["title_h"] + body_h + _M["toggle_h"]

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_one_port_on_a_vertical_side_sits_at_body_center(self, side):
        body_h = body_height(1, _M)
        placed = port_positions_by_side({side: ["a"]}, body_h, self._heights(body_h), _M)
        x = 0.0 if side == "left" else _M["node_width"]
        assert placed == {"a": (x, _M["title_h"] + body_h / 2)}

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_several_ports_on_a_vertical_side_use_slots_in_order(self, side):
        body_h = body_height(3, _M)
        placed = port_positions_by_side(
            {side: ["a", "b", "c"]}, body_h, self._heights(body_h), _M
        )
        ys = [placed[name][1] for name in "abc"]
        assert ys == pytest.approx(
            [_M["title_h"] + _M["port_slot"] / 2 + i * _M["port_slot"] for i in range(3)]
        )

    @pytest.mark.parametrize("side", ["top", "bottom"])
    def test_ports_on_a_horizontal_side_are_centered_and_ordered(self, side):
        body_h = body_height(0, _M)
        card_h = self._heights(body_h)
        placed = port_positions_by_side({side: ["a", "b", "c"]}, body_h, card_h, _M)
        xs = [placed[name][0] for name in "abc"]
        assert xs == sorted(xs)
        assert sum(xs) / 3 == pytest.approx(_M["node_width"] / 2)
        expected_y = 0.0 if side == "top" else card_h
        assert {placed[name][1] for name in "abc"} == {expected_y}

    def test_one_port_on_a_horizontal_side_is_centered(self):
        body_h = body_height(0, _M)
        placed = port_positions_by_side({"top": ["a"]}, body_h, 99.0, _M)
        assert placed == {"a": (_M["node_width"] / 2, 0.0)}

    def test_inputs_then_output_order_on_a_shared_side(self):
        body_h = body_height(3, _M)
        placed = port_positions_by_side(
            {"left": ["a", "b", "output"], "top": ["c"]}, body_h, 99.0, _M
        )
        assert placed["a"][1] < placed["b"][1] < placed["output"][1]
        assert placed["c"][1] == 0.0

    def test_mixed_sides_place_every_port(self):
        placed = port_positions_by_side(
            {"left": ["a"], "right": ["b"], "top": ["c"], "bottom": ["d"]},
            body_height(1, _M),
            99.0,
            _M,
        )
        assert set(placed) == {"a", "b", "c", "d"}

    @pytest.mark.parametrize(
        ("in_side", "out_side", "n"),
        [("left", "right", 1), ("left", "right", 3), ("top", "top", 3), ("left", "left", 2),
         ("top", "left", 2), ("bottom", "right", 4)],
    )
    def test_matches_the_single_side_form(self, in_side, out_side, n):
        body_h = body_height(n + 1, _M)
        card_h = self._heights(body_h)
        ins, out = port_positions(n, in_side, out_side, body_h, card_h, _M)
        names = [f"p{i}" for i in range(n)]
        sides = {in_side: list(names)}
        sides.setdefault(out_side, []).append("output")
        placed = port_positions_by_side(sides, body_h, card_h, _M)
        assert [placed[name] for name in names] == pytest.approx(list(ins))
        assert placed["output"] == pytest.approx(out)

    def test_invalid_side_raises(self):
        with pytest.raises(ValueError):
            port_positions_by_side({"diagonal": ["a"]}, 10.0, 50.0, _M)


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


def _no_duplicates_or_collinear(points):
    for a, b in zip(points, points[1:], strict=False):
        assert a != b
    for a, b, c in zip(points, points[1:], points[2:], strict=False):
        assert (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) != 0.0


class TestElbowPointsWaypoints:
    def test_no_waypoints_is_unchanged(self):
        args = ((0.0, 0.0), (1.0, 0.0), (100.0, 50.0), (-1.0, 0.0), 10.0)
        assert elbow_points(*args, ()) == elbow_points(*args)

    def test_horizontal_normals_detour(self):
        points = elbow_points(
            (0.0, 0.0), (1.0, 0.0), (200.0, 100.0), (-1.0, 0.0), 20.0,
            [(100.0, -50.0), (150.0, -50.0)],
        )
        assert points == [
            (0.0, 0.0), (100.0, 0.0), (100.0, -50.0),
            (150.0, -50.0), (150.0, 100.0), (200.0, 100.0),
        ]
        _no_duplicates_or_collinear(points)

    def test_vertical_normals_detour(self):
        points = elbow_points(
            (0.0, 0.0), (0.0, 1.0), (100.0, 200.0), (0.0, -1.0), 20.0,
            [(-50.0, 60.0), (-50.0, 150.0)],
        )
        assert points == [
            (0.0, 0.0), (0.0, 60.0), (-50.0, 60.0),
            (-50.0, 150.0), (100.0, 150.0), (100.0, 200.0),
        ]
        _no_duplicates_or_collinear(points)

    def test_mixed_normals(self):
        points = elbow_points(
            (0.0, 0.0), (1.0, 0.0), (100.0, 200.0), (0.0, -1.0), 20.0,
            [(60.0, 100.0)],
        )
        assert points == [
            (0.0, 0.0), (60.0, 0.0), (60.0, 100.0), (100.0, 100.0), (100.0, 200.0),
        ]

    def test_waypoint_on_the_port_axis_adds_no_duplicate(self):
        points = elbow_points(
            (0.0, 0.0), (1.0, 0.0), (200.0, 100.0), (-1.0, 0.0), 20.0,
            [(100.0, 0.0), (100.0, 100.0)],
        )
        assert points == [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (200.0, 100.0)]
        _no_duplicates_or_collinear(points)

    def test_misaligned_consecutive_waypoints_stay_orthogonal(self):
        points = elbow_points(
            (0.0, 0.0), (1.0, 0.0), (200.0, 100.0), (-1.0, 0.0), 20.0,
            [(100.0, -50.0), (150.0, 40.0)],
        )
        for a, b in zip(points, points[1:], strict=False):
            assert a[0] == b[0] or a[1] == b[1]


class TestInteriorSegments:
    ARGS = ((0.0, 0.0), (1.0, 0.0), (200.0, 100.0), (-1.0, 0.0), 20.0)
    WAYPOINTS = [(100.0, -50.0), (150.0, -50.0)]

    def _route(self):
        return elbow_route(*self.ARGS, self.WAYPOINTS)

    def test_stub_ends_are_marked_and_kept(self):
        route = self._route()
        assert route.points[route.a1] == (20.0, 0.0)
        assert route.points[route.a2] == (180.0, 100.0)
        assert route.points[0] == (0.0, 0.0) and route.points[-1] == (200.0, 100.0)

    def test_segments_between_the_stub_ends(self):
        assert interior_segments(self._route()) == [
            (1, "h"), (2, "v"), (3, "h"), (4, "v"), (5, "h"),
        ]

    def test_default_route_segments(self):
        route = elbow_route(*self.ARGS)
        assert [o for _i, o in interior_segments(route)] == ["h", "v", "h"]

    def test_diagonal_segment_is_not_draggable(self):
        from _pva.views.canvas.card_layout import ElbowRoute

        route = ElbowRoute(
            ((0.0, 0.0), (10.0, 0.0), (20.0, 20.0), (30.0, 20.0), (40.0, 20.0)), 1, 3
        )
        assert interior_segments(route) == [(2, "h")]


class TestShiftSegment:
    ARGS = ((0.0, 0.0), (1.0, 0.0), (200.0, 100.0), (-1.0, 0.0), 20.0)
    WAYPOINTS = [(100.0, -50.0), (150.0, -50.0)]

    def _route(self):
        return elbow_route(*self.ARGS, self.WAYPOINTS)

    def test_horizontal_segment_moves_only_y(self):
        shifted = shift_segment(self.WAYPOINTS, self._route(), 3, 99.0, 10.0)
        assert shifted == [(100.0, 0.0), (100.0, -40.0), (150.0, -40.0), (150.0, 100.0)]

    def test_vertical_segment_moves_only_x(self):
        shifted = shift_segment(self.WAYPOINTS, self._route(), 2, 7.0, 99.0)
        assert shifted == [(107.0, 0.0), (107.0, -50.0), (150.0, -50.0), (150.0, 100.0)]

    def test_stub_adjacent_segment_keeps_a_copy_of_the_stub_end(self):
        shifted = shift_segment(self.WAYPOINTS, self._route(), 1, 0.0, 10.0)
        assert shifted[0] == (20.0, 10.0)
        assert shifted == [
            (20.0, 10.0), (100.0, 10.0), (100.0, -50.0), (150.0, -50.0), (150.0, 100.0),
        ]

    def test_arrival_side_stub_segment(self):
        shifted = shift_segment(self.WAYPOINTS, self._route(), 5, 0.0, 10.0)
        assert shifted == [
            (100.0, 0.0), (100.0, -50.0), (150.0, -50.0), (150.0, 110.0), (180.0, 110.0),
        ]

    def test_first_edit_of_the_automatic_route_materializes_its_corners(self):
        route = elbow_route(*self.ARGS)
        shifted = shift_segment((), route, 2, 30.0, 0.0)
        assert shifted == [(130.0, 0.0), (130.0, 100.0)]

    def test_result_reroutes_orthogonally(self):
        route = self._route()
        for index, _orientation in interior_segments(route):
            shifted = shift_segment(self.WAYPOINTS, route, index, 13.0, 17.0)
            points = elbow_points(*self.ARGS, shifted)
            for a, b in zip(points, points[1:], strict=False):
                assert a[0] == b[0] or a[1] == b[1]

    def test_non_draggable_segment_raises(self):
        with pytest.raises(ValueError):
            shift_segment(self.WAYPOINTS, self._route(), 0, 1.0, 1.0)


class TestWaypointEdits:
    ARGS = ((0.0, 0.0), (1.0, 0.0), (200.0, 100.0), (-1.0, 0.0), 20.0)
    WAYPOINTS = [(100.0, -50.0), (150.0, -50.0)]

    def test_insert_projects_onto_a_horizontal_segment(self):
        route = elbow_route(*self.ARGS, self.WAYPOINTS)
        edited = insert_waypoint(self.WAYPOINTS, route, 3, (120.0, -80.0))
        assert edited == [
            (100.0, 0.0), (100.0, -50.0), (120.0, -50.0), (150.0, -50.0), (150.0, 100.0),
        ]

    def test_insert_projects_onto_a_vertical_segment(self):
        route = elbow_route(*self.ARGS, self.WAYPOINTS)
        edited = insert_waypoint(self.WAYPOINTS, route, 2, (130.0, -20.0))
        assert edited[:3] == [(100.0, 0.0), (100.0, -20.0), (100.0, -50.0)]

    def test_inserted_point_keeps_the_route_shape(self):
        route = elbow_route(*self.ARGS, self.WAYPOINTS)
        edited = insert_waypoint(self.WAYPOINTS, route, 3, (120.0, -80.0))
        assert elbow_points(*self.ARGS, edited) == elbow_points(*self.ARGS, self.WAYPOINTS)

    def test_remove_waypoint(self):
        assert remove_waypoint([(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)], 1) == [
            (1.0, 2.0), (5.0, 6.0),
        ]
        assert remove_waypoint([(1.0, 2.0)], 0) == []


class TestSegmentIntersection:
    def test_crossing(self):
        assert segments_intersect((0, 0), (10, 10), (0, 10), (10, 0))

    def test_touching_at_an_endpoint(self):
        assert segments_intersect((0, 0), (10, 0), (10, 0), (10, 10))
        assert segments_intersect((0, 0), (10, 0), (5, 0), (5, 10))  # T junction

    def test_parallel_disjoint(self):
        assert not segments_intersect((0, 0), (10, 0), (0, 5), (10, 5))

    def test_collinear_overlap(self):
        assert segments_intersect((0, 0), (10, 0), (5, 0), (15, 0))

    def test_collinear_disjoint(self):
        assert not segments_intersect((0, 0), (10, 0), (11, 0), (20, 0))

    def test_disjoint_non_parallel(self):
        assert not segments_intersect((0, 0), (10, 0), (20, -5), (20, 5))

    def test_polyline_crosses(self):
        polyline = [(0, 0), (100, 0), (100, 100)]
        assert polyline_crosses(polyline, (50, -10), (50, 10))
        assert polyline_crosses(polyline, (90, 50), (110, 50))
        assert not polyline_crosses(polyline, (0, 50), (50, 50))


class TestSnapHelpers:
    def test_snap_value_rounds_to_the_nearest_multiple(self):
        assert snap_value(11.0, 24.0) == 0.0
        assert snap_value(13.0, 24.0) == 24.0
        assert snap_value(-13.0, 24.0) == -24.0
        assert snap_value(-11.0, 24.0) == 0.0

    def test_half_cell_ties_round_up(self):
        assert snap_value(12.0, 24.0) == 24.0
        assert snap_value(36.0, 24.0) == 48.0
        assert snap_value(-12.0, 24.0) == 0.0

    def test_exact_multiples_are_unchanged(self):
        assert snap_value(48.0, 24.0) == 48.0
        assert snap_value(-72.0, 24.0) == -72.0

    def test_snap_point_snaps_both_axes(self):
        assert snap_point(25.0, -30.0, 24.0) == (24.0, -24.0)

    def test_grid_snap_gating(self, restore_style):
        assert style.APP["snap_nodes"] is False
        style.APP["show_grid"] = True
        assert grid_snap("nodes") is None
        style.APP["snap_nodes"] = True
        assert grid_snap("nodes") == style.METRICS["grid_spacing"]
        assert grid_snap("links") is None
        style.APP["snap_links"] = True
        assert grid_snap("links") == style.METRICS["grid_spacing"]
        style.APP["show_grid"] = False
        assert grid_snap("nodes") is None
        assert grid_snap("links") is None
