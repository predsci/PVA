"""Tests for ``views/canvas/layout.py``'s :func:`layered_layout`.

Pure and headless: no Qt import at all -- unlike most of the canvas
test suite, this module needs no ``qapp``/``offscreen_qapp`` fixture.
"""

from __future__ import annotations

import random

from _pva.views.canvas.layout import layered_layout


def _uniform_sizes(width: float = 10.0, height: float = 10.0):
    def sizes(_unit_id):
        return (width, height)

    return sizes


class TestChain:
    def test_chain_lands_in_one_row_with_strictly_increasing_x(self):
        positions = layered_layout(
            [1, 2, 3], [(1, 2), (2, 3)], _uniform_sizes(), col_gap=10.0, row_gap=5.0
        )
        ys = {positions[i][1] for i in (1, 2, 3)}
        assert len(ys) == 1  # one row
        xs = [positions[i][0] for i in (1, 2, 3)]
        assert xs == sorted(xs)
        assert len(set(xs)) == 3  # strictly increasing


class TestFanInOut:
    def test_fan_out_then_in_stacks_the_middle_layer(self):
        # 1 -> {2, 3} -> 4 (a diamond): 2 and 3 must share a column
        # (rank 1) and be stacked (different y, same x).
        positions = layered_layout(
            [1, 2, 3, 4],
            [(1, 2), (1, 3), (2, 4), (3, 4)],
            _uniform_sizes(),
        )
        assert positions[2][0] == positions[3][0]
        assert positions[2][1] != positions[3][1]
        assert positions[1][0] < positions[2][0] < positions[4][0]


class TestEventEdgesAreTheCallersConcern:
    def test_an_unfiltered_extra_edge_changes_the_result(self):
        """``layered_layout`` has no notion of edge "kind" at all --
        SCHEMA "Optimize Layout" puts the data-vs-event filtering on
        the caller (``src_port is None``); an event edge left in by
        mistake is indistinguishable from a data edge here and *will*
        change the layout, proving the contract matters rather than
        happening to be harmless."""
        base_edges = [(1, 2)]
        without = layered_layout([1, 2, 3], base_edges, _uniform_sizes())
        with_extra = layered_layout(
            [1, 2, 3], [*base_edges, (1, 3)], _uniform_sizes()
        )
        assert without[3][0] == without[1][0]  # 3 stayed a rank-0 source
        assert with_extra[3][0] != with_extra[1][0]  # now pulled to rank 1


class TestOutsideIdsIgnored:
    def test_edge_touching_an_id_outside_ids_is_dropped(self):
        positions = layered_layout([1, 2], [(1, 2), (2, 99)], _uniform_sizes())
        assert set(positions) == {1, 2}
        assert positions[1][0] < positions[2][0]

    def test_missing_endpoint_alone_does_not_crash(self):
        positions = layered_layout([1], [(1, 99)], _uniform_sizes())
        assert set(positions) == {1}
        assert positions[1] == (0.0, 0.0)


class TestDeterminism:
    def test_same_input_different_order_same_result(self):
        sizes = _uniform_sizes(12.0, 7.0)
        a = layered_layout([3, 1, 2], [(1, 2), (1, 3)], sizes)
        b = layered_layout([1, 2, 3], [(1, 3), (1, 2)], sizes)
        assert a == b

    def test_repeated_calls_are_identical(self):
        sizes = _uniform_sizes()
        edges = [(1, 2), (1, 3), (2, 4), (3, 4)]
        first = layered_layout([1, 2, 3, 4], edges, sizes)
        second = layered_layout([1, 2, 3, 4], edges, sizes)
        assert first == second


class TestGroupAsUnitRigidShift:
    def test_a_tagged_group_unit_is_placed_like_any_other_unit(self):
        # A caller mixing node and group ids tags them (mirrors
        # views/canvas/stacking.py's Entry) so they can never collide;
        # layered_layout itself only cares that ids are hashable.
        ids = [("node", 1), ("group", 1), ("node", 2)]
        edges = [(("node", 1), ("group", 1)), (("group", 1), ("node", 2))]
        positions = layered_layout(ids, edges, _uniform_sizes())
        assert positions[("node", 1)][0] < positions[("group", 1)][0]
        assert positions[("group", 1)][0] < positions[("node", 2)][0]
        # The group unit's own box is what actually gets a computed
        # target position -- the caller then shifts every one of its
        # real transitive members by the delta from its *current*
        # position to this one (GraphEditingController.optimize_layout);
        # this pure function only ever moves the tagged unit itself.
        assert ("group", 1) in positions


class TestEmptySet:
    def test_empty_ids_returns_empty_mapping(self):
        assert layered_layout([], [], _uniform_sizes()) == {}

    def test_empty_ids_ignores_edges_too(self):
        assert layered_layout([], [(1, 2)], _uniform_sizes()) == {}


class TestNoOverlaps:
    def test_no_overlaps_for_a_random_dag(self):
        rng = random.Random(1234)
        n = 16
        ids = list(range(n))
        edges = [(i, j) for i in ids for j in ids if i < j and rng.random() < 0.25]
        sizes = {i: (rng.uniform(20.0, 90.0), rng.uniform(20.0, 90.0)) for i in ids}
        positions = layered_layout(
            ids, edges, lambda i: sizes[i], col_gap=8.0, row_gap=4.0
        )

        rects = []
        for i in ids:
            x, y = positions[i]
            w, h = sizes[i]
            rects.append((x, y, x + w, y + h))

        for a in range(len(rects)):
            for b in range(a + 1, len(rects)):
                ax0, ay0, ax1, ay1 = rects[a]
                bx0, by0, bx1, by1 = rects[b]
                overlaps = not (
                    ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0
                )
                assert not overlaps, (ids[a], ids[b])


class TestOrigin:
    def test_origin_offsets_every_position(self):
        sizes = _uniform_sizes()
        base = layered_layout([1, 2], [(1, 2)], sizes)
        shifted = layered_layout([1, 2], [(1, 2)], sizes, origin=(100.0, -50.0))
        for unit_id in (1, 2):
            assert shifted[unit_id] == (
                base[unit_id][0] + 100.0,
                base[unit_id][1] - 50.0,
            )
