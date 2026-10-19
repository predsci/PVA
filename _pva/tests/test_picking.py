"""Tests for base/picking.py (SCHEMA § Plotter): the raw ``PickHits``
bundle a pick firing carries between the viewport's VTK callback and
the app boundary that converts it to the declared ``dataset(stack)``
event payload.  Headless -- no Qt, no live VTK.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

import dataclasses

from _pva.base.picking import MeshPick, PickHits, hits_to_stack, order_by_distance


class TestPickHitsConstructors:
    def test_single_is_one_row_with_hit_zero(self):
        hits = PickHits.single((1.0, 2.0, 3.0))
        np.testing.assert_array_equal(hits.points, [[1.0, 2.0, 3.0]])
        np.testing.assert_array_equal(hits.hit, [0])

    def test_nearest_zeros_hit_for_every_row(self):
        hits = PickHits.nearest([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        assert hits.points.shape == (3, 3)
        np.testing.assert_array_equal(hits.hit, [0, 0, 0])

    def test_coerce_passes_pickhits_through_and_wraps_a_bare_triple(self):
        hits = PickHits.nearest([[1.0, 2.0, 3.0]])
        assert PickHits.coerce(hits) is hits

        coerced = PickHits.coerce((1.0, 2.0, 3.0))
        np.testing.assert_array_equal(coerced.points, [[1.0, 2.0, 3.0]])
        np.testing.assert_array_equal(coerced.hit, [0])

    def test_coerce_wraps_an_n_by_3_array(self):
        coerced = PickHits.coerce([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        assert coerced.points.shape == (2, 3)
        np.testing.assert_array_equal(coerced.hit, [0, 0])

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            PickHits(np.zeros((3, 3)), np.zeros(2))

    def test_concatenate_repeats_group_index_per_row(self):
        group0 = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        group1 = [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
        hits = PickHits.concatenate([group0, group1])
        assert hits.points.shape == (5, 3)
        np.testing.assert_array_equal(hits.hit, [0, 0, 1, 1, 1])


class TestOrderByDistance:
    def test_order_by_distance_is_nearest_first_and_stable(self):
        positions = [[0.0, 0.0, -4.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
        origin = (0.0, 0.0, 10.0)
        order = order_by_distance(positions, origin)
        np.testing.assert_array_equal(order, [1, 2, 0])


class TestHitsToStack:
    def test_hits_to_stack_cartesian_converts_and_attaches_int_hit(self):
        hits = PickHits.concatenate(
            [[[1.0, 0.0, 0.0]], [[0.0, 2.0, 0.0]]]
        )
        stack = hits_to_stack(hits, frame="cartesian")
        assert stack.r.size == 2
        assert "hit" in stack.values
        hit = stack.values["hit"]
        assert hit.dtype.kind == "i"
        assert hit.unit == u.dimensionless_unscaled
        np.testing.assert_array_equal(hit.value, [0, 1])

    def test_hits_to_stack_spherical_is_raw(self):
        hits = PickHits.single((1.5, 0.3, 0.7))
        stack = hits_to_stack(hits, frame="spherical")
        assert stack.r.to_value("R_sun")[0] == pytest.approx(1.5)
        assert stack.t.to_value("rad")[0] == pytest.approx(0.3)
        assert stack.p.to_value("rad")[0] == pytest.approx(0.7)

    def test_hits_to_stack_single_hit_still_carries_hit_zero(self):
        hits = PickHits.single((1.0, 0.0, 0.0))
        stack = hits_to_stack(hits, frame="cartesian")
        np.testing.assert_array_equal(stack.values["hit"].value, [0])


class TestMeshPick:
    def test_construction_carries_the_node_and_the_dataset_itself(self):
        data = object()
        pick = MeshPick(7, data)
        assert pick.node_id == 7
        assert pick.data is data

    def test_is_frozen(self):
        pick = MeshPick(7, object())
        with pytest.raises(dataclasses.FrozenInstanceError):
            pick.node_id = 8  # type: ignore[misc]
