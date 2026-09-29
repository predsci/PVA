"""Tests for base/stacktime.py: the pure stack time-scale helpers
shared by Stack Slice, Spacecraft Read, the Accumulator, and
the mesh/Plot/exporter coloring path."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import StackDataset
from _pva.base.dataset import FieldLines
from _pva.base.errors import ValidationError
from _pva.base import stacktime as st
from _pva.tests.helpers import make_stack


def _timed_stack(times, r=None):
    n = len(times)
    r = u.Quantity(np.arange(1.0, n + 1.0), u.R_sun) if r is None else r
    t = u.Quantity(np.zeros(n), u.rad)
    p = u.Quantity(np.zeros(n), u.rad)
    return StackDataset(r, t, p, {"v": u.Quantity(np.arange(n, dtype=float))}, time=u.Quantity(times, u.day))


class TestEntryCountAndTakeEntries:
    def test_entry_count_1d(self):
        s = _timed_stack([0.0, 1.0, 2.0])
        assert st.entry_count(s) == 3

    def test_take_entries_1d(self):
        s = _timed_stack([0.0, 1.0, 2.0])
        out = st.take_entries(s, np.array([0, 2]))
        np.testing.assert_allclose(out.r.value, [1.0, 3.0])
        np.testing.assert_allclose(out.time.value, [0.0, 2.0])

    def test_take_entries_2d_fieldlines(self):
        bundle = np.random.default_rng(0).random((4, 3, 7)) * u.R_sun
        fl = FieldLines.from_bundle(bundle, time=u.Quantity(np.arange(4.0), u.day))
        out = st.take_entries(fl, np.array([1, 3]))
        assert isinstance(out, FieldLines)
        assert out.r.shape == (2, 7)
        np.testing.assert_allclose(out.time.value, [1.0, 3.0])

    def test_take_entries_no_time(self):
        s = make_stack((3,))
        out = st.take_entries(s, np.array([0, 1]))
        assert out.time is None


class TestRequireTime:
    def test_require_time_returns_scale(self):
        s = _timed_stack([0.0, 1.0])
        assert st.require_time(s) is s.time

    def test_require_time_raises_naming_set_time(self):
        with pytest.raises(ValidationError, match="Set Time"):
            st.require_time(make_stack((3,)))


class TestWindowMask:
    def test_both_bounds(self):
        mask = st.window_mask(np.array([0.0, 1.0, 2.0, 3.0]), 1.0, 2.0)
        np.testing.assert_array_equal(mask, [False, True, True, False])

    def test_open_low(self):
        mask = st.window_mask(np.array([0.0, 1.0, 2.0]), None, 1.0)
        np.testing.assert_array_equal(mask, [True, True, False])

    def test_open_high(self):
        mask = st.window_mask(np.array([0.0, 1.0, 2.0]), 1.0, None)
        np.testing.assert_array_equal(mask, [False, True, True])

    def test_both_open(self):
        mask = st.window_mask(np.array([0.0, 1.0, 2.0]), None, None)
        np.testing.assert_array_equal(mask, [True, True, True])


class TestInstant:
    def test_nearest_tie_goes_to_lower(self):
        s = _timed_stack([0.0, 1.0])
        out = st.instant(s, 0.5, mode="nearest")
        np.testing.assert_allclose(out.time.value, [0.0])

    def test_nearest_exact_hit(self):
        s = _timed_stack([0.0, 1.0, 2.0])
        out = st.instant(s, 1.0, mode="nearest")
        np.testing.assert_allclose(out.time.value, [1.0])

    def test_nearest_clamps_low_end(self):
        s = _timed_stack([0.0, 1.0, 2.0])
        out = st.instant(s, -10.0, mode="nearest")
        np.testing.assert_allclose(out.time.value, [0.0])

    def test_nearest_clamps_high_end(self):
        s = _timed_stack([0.0, 1.0, 2.0])
        out = st.instant(s, 10.0, mode="nearest")
        np.testing.assert_allclose(out.time.value, [2.0])

    def test_linear_clamps_both_ends(self):
        s = _timed_stack([0.0, 1.0, 2.0])
        lo = st.instant(s, -10.0, mode="linear")
        hi = st.instant(s, 10.0, mode="linear")
        np.testing.assert_allclose(lo.r.value, [1.0])
        np.testing.assert_allclose(hi.r.value, [3.0])

    def test_linear_midpoint_values_and_time(self):
        s = _timed_stack([0.0, 1.0])
        out = st.instant(s, 0.5, mode="linear")
        np.testing.assert_allclose(out.time.value, [0.5])
        np.testing.assert_allclose(out.values["v"].value, [0.5])

    def test_linear_midpoint_crosses_the_phi_seam_the_short_way(self):
        # Two points at colatitude 1 rad, phi = 0.1 and 2*pi - 0.1 --
        # the short way through the seam lands near phi = 0 (mod 2*pi),
        # not the long way around at phi = pi.
        r = u.Quantity([1.0, 1.0], u.R_sun)
        t = u.Quantity([1.0, 1.0], u.rad)
        p = u.Quantity([0.1, 2 * np.pi - 0.1], u.rad)
        s = StackDataset(r, t, p, {}, time=u.Quantity([0.0, 1.0], u.day))
        out = st.instant(s, 0.5, mode="linear")
        wrapped = float(out.p.value[0]) % (2 * np.pi)
        assert wrapped < 0.05 or wrapped > 2 * np.pi - 0.05

    def test_linear_naive_fallback_for_incompatible_units(self):
        # r/t/p in plain meters/seconds (not R_sun/rad-compatible, not
        # dimensionless either) -- falls back to a naive per-axis lerp
        # instead of raising through the Cartesian round trip.
        r = u.Quantity([1.0, 3.0], u.m)
        t = u.Quantity([2.0, 4.0], u.s)
        p = u.Quantity([0.0, 0.0], u.m)
        s = StackDataset(r, t, p, {}, time=u.Quantity([0.0, 1.0], u.day))
        out = st.instant(s, 0.5, mode="linear")
        np.testing.assert_allclose(out.r.value, [2.0])
        np.testing.assert_allclose(out.t.value, [3.0])

    def test_linear_value_units_converted(self):
        # _lerp_entries converts b's value array to a's unit before
        # blending -- exercised directly since instant()'s own two
        # bracketing entries always share one source array (same unit
        # by construction).
        a = StackDataset(
            u.Quantity([1.0], u.R_sun),
            u.Quantity([0.0], u.rad),
            u.Quantity([0.0], u.rad),
            {"v": u.Quantity([0.0], u.s)},
            time=u.Quantity([0.0], u.day),
        )
        b = StackDataset(
            u.Quantity([1.0], u.R_sun),
            u.Quantity([0.0], u.rad),
            u.Quantity([0.0], u.rad),
            {"v": u.Quantity([1.0], u.h)},  # 1 hour == 3600 s
            time=u.Quantity([1.0], u.day),
        )
        out = st._lerp_entries(a, b, 0.5, 0.5)
        assert out.values["v"].unit == u.s
        np.testing.assert_allclose(out.values["v"].value, [1800.0])

    def test_instant_requires_time(self):
        with pytest.raises(ValidationError, match="Set Time"):
            st.instant(make_stack((3,)), 0.0)

    def test_instant_unknown_mode_raises(self):
        with pytest.raises(ValidationError, match="mode"):
            st.instant(_timed_stack([0.0, 1.0]), 0.5, mode="cubic")


class TestSortByTime:
    def test_already_sorted_stack_is_unchanged(self):
        # A StackDataset's own construction already enforces a
        # strictly-increasing time scale, so the only inputs
        # sort_by_time can ever see are already sorted -- it is an
        # idempotent no-op over that domain (still handy as an
        # explicit, defensive step in code assembling a stack from
        # not-yet-validated raw arrays upstream of construction).
        s = _timed_stack([0.0, 1.0, 2.0])
        out = st.sort_by_time(s)
        np.testing.assert_allclose(out.time.value, s.time.value)
        np.testing.assert_allclose(out.r.value, s.r.value)

    def test_identity_without_a_scale(self):
        s = make_stack((3,))
        assert st.sort_by_time(s) is s


class TestBroadcastTime:
    def test_1d(self):
        s = _timed_stack([0.0, 1.0, 2.0])
        np.testing.assert_allclose(st.broadcast_time(s), [0.0, 1.0, 2.0])

    def test_2d_repeats_per_line(self):
        bundle = np.zeros((2, 3, 4)) * u.R_sun
        fl = FieldLines.from_bundle(bundle, time=u.Quantity([5.0, 6.0], u.day))
        out = st.broadcast_time(fl)
        assert out.shape == (2, 4)
        np.testing.assert_allclose(out[0], [5.0, 5.0, 5.0, 5.0])
        np.testing.assert_allclose(out[1], [6.0, 6.0, 6.0, 6.0])


class TestConcatWithTime:
    def test_sorted_across_entries(self):
        a = _timed_stack([0.0, 2.0])
        b = _timed_stack([1.0, 3.0])
        order, time = st.concat_with_time([a, b])
        np.testing.assert_array_equal(order, [0, 2, 1, 3])
        np.testing.assert_allclose(time.value, [0.0, 1.0, 2.0, 3.0])

    def test_ties_drop_the_scale(self):
        a = _timed_stack([0.0, 1.0])
        b = _timed_stack([1.0, 2.0])
        order, time = st.concat_with_time([a, b])
        assert time is None
        assert order.shape == (4,)

    def test_missing_time_drops_the_scale(self):
        a = _timed_stack([0.0, 1.0])
        b = make_stack((2,))
        order, time = st.concat_with_time([a, b])
        assert time is None
        np.testing.assert_array_equal(order, [0, 1, 2, 3])
