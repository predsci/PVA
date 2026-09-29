"""Tests for _pva/views/canvas/stacking.py: the pure, Qt-free canvas
z-ordering bookkeeping (SCHEMA, "Groups" -- Stacking order)."""

from __future__ import annotations

import pytest

from _pva.base.groups import Group
from _pva.views.canvas import stacking
from _pva.views.canvas.stacking import (
    NOTE_LIFT,
    StackOrder,
    compute_z,
    group_entry,
    node_entry,
    selection_entries,
)


# -----------------------------------------------------------------------------
# StackOrder: ensure / remove / move
# -----------------------------------------------------------------------------


class TestEnsure:
    def test_ensure_appends_on_top_and_is_idempotent(self):
        order = StackOrder()
        a, b = node_entry(1), node_entry(2)
        assert order.ensure(a, None) is True
        assert order.ensure(b, None) is True
        assert order.entries(None) == (a, b)
        # Already in this container -- no-op, order untouched.
        assert order.ensure(a, None) is False
        assert order.entries(None) == (a, b)

    def test_ensure_moves_from_another_container(self):
        order = StackOrder()
        a = node_entry(1)
        order.ensure(a, 10)
        assert order.ensure(a, None) is True
        assert order.container_of(a) is None
        assert order.entries(10) == ()


class TestRemove:
    def test_remove_unknown_is_noop_false(self):
        order = StackOrder()
        assert order.remove(node_entry(99)) is False

    def test_remove_known_drops_it(self):
        order = StackOrder()
        a = node_entry(1)
        order.ensure(a, None)
        assert order.remove(a) is True
        assert order.entries(None) == ()
        with pytest.raises(KeyError):
            order.container_of(a)


class TestMove:
    def test_move_lands_on_top_of_new_container(self):
        order = StackOrder()
        a, b = node_entry(1), node_entry(2)
        order.ensure(a, 10)
        order.ensure(b, 20)
        assert order.move(a, 20) is True
        assert order.container_of(a) == 20
        assert order.entries(20) == (b, a)

    def test_move_already_on_top_is_noop(self):
        order = StackOrder()
        a, b = node_entry(1), node_entry(2)
        order.ensure(a, None)
        order.ensure(b, None)
        assert order.move(b, None) is False
        assert order.entries(None) == (a, b)


# -----------------------------------------------------------------------------
# StackOrder: send_to_back / send_backward / send_forward / send_to_front
# -----------------------------------------------------------------------------


def _order_of(*ids: int) -> StackOrder:
    order = StackOrder()
    for i in ids:
        order.ensure(node_entry(i), None)
    return order


class TestSingleSelection:
    def test_send_to_back_front_single(self):
        order = _order_of(1, 2, 3)
        b = node_entry(2)
        assert order.send_to_back([b]) is True
        assert order.entries(None) == (b, node_entry(1), node_entry(3))
        order2 = _order_of(1, 2, 3)
        assert order2.send_to_front([b]) is True
        assert order2.entries(None) == (node_entry(1), node_entry(3), b)

    def test_backward_forward_single_step(self):
        order = _order_of(1, 2, 3)
        c = node_entry(3)
        assert order.send_backward([c]) is True
        assert order.entries(None) == (node_entry(1), c, node_entry(2))
        order2 = _order_of(1, 2, 3)
        a = node_entry(1)
        assert order2.send_forward([a]) is True
        assert order2.entries(None) == (node_entry(2), a, node_entry(3))

    def test_noop_at_extremes_returns_false(self):
        order = _order_of(1, 2, 3)
        a = node_entry(1)
        c = node_entry(3)
        assert order.send_backward([a]) is False
        assert order.send_to_back([a]) is False
        assert order.send_forward([c]) is False
        assert order.send_to_front([c]) is False


class TestMultiSelectPreservesRelativeOrder:
    """[a, b, c, d, e], selected = [b, d] -- every action on the pair."""

    @staticmethod
    def _entries():
        return [node_entry(i) for i in range(5)]  # a..e as 0..4

    def test_send_to_back(self):
        order = _order_of(0, 1, 2, 3, 4)
        a, b, c, d, e = self._entries()
        assert order.send_to_back([b, d]) is True
        assert order.entries(None) == (b, d, a, c, e)

    def test_send_to_front(self):
        order = _order_of(0, 1, 2, 3, 4)
        a, b, c, d, e = self._entries()
        assert order.send_to_front([b, d]) is True
        assert order.entries(None) == (a, c, e, b, d)

    def test_send_backward_moves_each_selected_entry_back_one(self):
        order = _order_of(0, 1, 2, 3, 4)
        a, b, c, d, e = self._entries()
        assert order.send_backward([b, d]) is True
        assert order.entries(None) == (b, a, d, c, e)

    def test_send_forward_moves_each_selected_entry_forward_one(self):
        order = _order_of(0, 1, 2, 3, 4)
        a, b, c, d, e = self._entries()
        assert order.send_forward([b, d]) is True
        assert order.entries(None) == (a, c, b, e, d)


class TestContiguousBlock:
    def test_contiguous_block_moves_as_unit_past_one_item(self):
        order = _order_of(0, 1, 2, 3)  # a, b, c, d
        a, b, c, d = (node_entry(i) for i in range(4))
        assert order.send_backward([b, c]) is True
        assert order.entries(None) == (b, c, a, d)


class TestApply:
    def test_apply_confines_each_entry_to_its_container(self):
        order = StackOrder()
        outer = [node_entry(i) for i in range(3)]
        for e in outer:
            order.ensure(e, None)
        inner = [node_entry(i) for i in range(10, 13)]
        for e in inner:
            order.ensure(e, 5)
        assert order.send_to_front([outer[0], inner[0]]) is True
        assert order.entries(None) == (outer[1], outer[2], outer[0])
        assert order.entries(5) == (inner[1], inner[2], inner[0])

    def test_apply_unknown_action_raises_value_error(self):
        order = _order_of(1, 2)
        with pytest.raises(ValueError):
            order.apply("nonsense", [node_entry(1)])


# -----------------------------------------------------------------------------
# sync()
# -----------------------------------------------------------------------------


class TestSync:
    def test_sync_initial_is_node_id_order(self):
        order = StackOrder()
        order.sync([3, 1, 2], [])
        assert order.entries(None) == (
            node_entry(1),
            node_entry(2),
            node_entry(3),
        )

    def test_sync_preserves_surviving_order_and_appends_arrivals_by_previous_rank(
        self,
    ):
        order = StackOrder()
        order.sync([1, 2, 3], [])
        # Reorder: bring 3 to the back.
        order.send_to_back([node_entry(3)])
        assert order.entries(None) == (node_entry(3), node_entry(1), node_entry(2))
        # A new node (4) arrives; the survivors keep their (reordered)
        # relative order, and the arrival lands on top (never seen
        # before -> infinite previous rank).
        order.sync([1, 2, 3, 4], [])
        assert order.entries(None) == (
            node_entry(3),
            node_entry(1),
            node_entry(2),
            node_entry(4),
        )

    def test_sync_ungroup_returns_members_to_parent_on_top_in_old_order(self):
        order = StackOrder()
        order.sync([1, 2, 3], [])
        group = Group(id=10, name="G", members=frozenset({1, 2}))
        order.sync([1, 2, 3], [group])
        assert order.entries(None) == (node_entry(3), group_entry(10))
        assert order.entries(10) == (node_entry(1), node_entry(2))
        # Ungroup: members return to the top level, keeping their old
        # relative order, landing on top (arrivals).
        order.sync([1, 2, 3], [])
        assert order.entries(None) == (
            node_entry(3),
            node_entry(1),
            node_entry(2),
        )

    def test_sync_drops_removed_entries(self):
        order = StackOrder()
        order.sync([1, 2, 3], [])
        order.sync([1, 3], [])
        assert order.entries(None) == (node_entry(1), node_entry(3))


class TestFlatten:
    def test_flatten_is_dfs_group_then_members_nested(self):
        order = StackOrder()
        outer = Group(id=100, name="P", members=frozenset({2}))
        inner = Group(id=200, name="C", members=frozenset({1}), parent=100)
        order.sync([1, 2, 3], [outer, inner])
        flat = order.flatten()
        assert flat.index(group_entry(100)) < flat.index(group_entry(200))
        assert flat.index(group_entry(200)) < flat.index(node_entry(1))
        assert flat.index(group_entry(100)) < flat.index(node_entry(2))
        assert set(flat) == {
            node_entry(1),
            node_entry(2),
            node_entry(3),
            group_entry(100),
            group_entry(200),
        }


# -----------------------------------------------------------------------------
# compute_z
# -----------------------------------------------------------------------------


class TestComputeZ:
    def test_compute_z_band_and_spacing(self):
        order = _order_of(1, 2, 3)
        stack_z = compute_z(order, 0.0, 1.0)
        values = [stack_z.z[node_entry(i)] for i in (1, 2, 3)]
        assert values == sorted(values)
        for v in values:
            assert 0.0 < v < 1.0
        assert values[1] - values[0] == pytest.approx(stack_z.unit)
        assert values[2] - values[1] == pytest.approx(stack_z.unit)

    def test_compute_z_box_below_every_member_recursively(self):
        order = StackOrder()
        outer = Group(id=100, name="P", members=frozenset({2}))
        inner = Group(id=200, name="C", members=frozenset({1}), parent=100)
        order.sync([1, 2, 3], [outer, inner])
        stack_z = compute_z(order, 0.0, 1.0)
        outer_z = stack_z.z[group_entry(100)]
        for entry in (group_entry(200), node_entry(1), node_entry(2)):
            assert outer_z < stack_z.z[entry]

    def test_compute_z_unit_contiguous(self):
        order = StackOrder()
        outer = Group(id=100, name="P", members=frozenset({1, 2}))
        order.sync([1, 2, 3], [outer])
        flat = order.flatten()
        ranks = {entry: i for i, entry in enumerate(flat)}
        group_rank = ranks[group_entry(100)]
        member_ranks = sorted(ranks[node_entry(i)] for i in (1, 2))
        assert member_ranks == [group_rank + 1, group_rank + 2]


class TestEdgeNoteEpsilonInvariants:
    def test_note_z_sits_just_above_its_anchor(self):
        order = _order_of(1)
        stack_z = compute_z(order, 0.0, 1.0)
        anchor_z = stack_z.z[node_entry(1)]
        note_z = anchor_z + NOTE_LIFT * stack_z.unit
        assert note_z > anchor_z
        assert note_z < anchor_z + stack_z.unit

    def test_edge_drop_removed(self):
        assert not hasattr(stacking, "EDGE_DROP")


# -----------------------------------------------------------------------------
# selection_entries
# -----------------------------------------------------------------------------


class TestSelectionEntries:
    def test_selection_entries_outermost_whole_group_only(self):
        outer = Group(id=100, name="P", members=frozenset({2}))
        inner = Group(id=200, name="C", members=frozenset({1}), parent=100)
        entries = selection_entries(
            selection=[1, 2], whole={100, 200}, groups=[outer, inner]
        )
        assert entries == [group_entry(100)]

    def test_selection_entries_partial_group_yields_member_nodes(self):
        group = Group(id=100, name="P", members=frozenset({1, 2}))
        entries = selection_entries(selection=[1, 3], whole=set(), groups=[group])
        assert set(entries) == {node_entry(1), node_entry(3)}

    def test_selection_entries_ungrouped_nodes_are_node_entries(self):
        entries = selection_entries(selection=[1, 2], whole=set(), groups=[])
        assert set(entries) == {node_entry(1), node_entry(2)}
