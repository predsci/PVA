"""Tests for the alignment rules."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base.align import (
    DEFAULT_RTOL,
    REMEDY,
    AlignmentResult,
    align_scale_scale,
    align_values_scale,
    align_values_values,
    broadcast_onto,
    scales_close,
)
from _pva.base import AlignmentError


def scales(nr=4, nt=3, nphi=2):
    return (
        np.linspace(1.0, 2.0, nr) * u.R_sun,
        np.linspace(0.1, 3.0, nt) * u.rad,
        np.linspace(0.0, 6.0, nphi) * u.rad,
    )


def values(nr=4, nt=3, nphi=2, unit=u.G):
    return np.arange(nr * nt * nphi, dtype=float).reshape(nr, nt, nphi) * unit


# ---------------------------------------------------------------------------
# scales_close
# ---------------------------------------------------------------------------


class TestScalesClose:
    def test_equal(self):
        a = np.linspace(1, 2, 5) * u.R_sun
        assert scales_close(a, a.copy())

    def test_unit_conversion(self):
        a = np.array([1.0, 2.0]) * u.km
        b = np.array([1000.0, 2000.0]) * u.m
        assert scales_close(a, b)

    def test_incompatible_units_false(self):
        assert not scales_close(np.ones(3) * u.km, np.ones(3) * u.s)

    def test_atol_floors_a_zero_endpoint(self):
        a = np.array([0.0, 1.0, 2.0]) * u.rad
        b = np.array([1e-9, 1.0, 2.0]) * u.rad
        assert not scales_close(a, b, rtol=1e-2, atol=0.0)  # purely relative: 0 vs 1e-9 fails
        assert scales_close(a, b, rtol=1e-2)  # default floor: rtol * one cell
        assert not scales_close(a, np.array([0.5, 1.0, 2.0]) * u.rad, rtol=1e-2)  # half a cell

    def test_length_mismatch_false(self):
        assert not scales_close(np.ones(3) * u.km, np.ones(4) * u.km)

    def test_rtol_boundary(self):
        a = np.array([1.0, 2.0]) * u.km
        b = np.array([1.0 + 5e-6, 2.0]) * u.km  # within default 1e-5
        c = np.array([1.0 + 5e-4, 2.0]) * u.km  # outside default
        assert scales_close(a, b)
        assert not scales_close(a, c)
        assert scales_close(a, c, rtol=1e-2)

    def test_accepts_oriented_scales(self):
        a = (np.linspace(1, 2, 4) * u.R_sun).reshape(4, 1, 1)
        b = np.linspace(1, 2, 4) * u.R_sun
        assert scales_close(a, b)


# ---------------------------------------------------------------------------
# values vs values
# ---------------------------------------------------------------------------


class TestValuesValues:
    def test_full_alignment_passes(self):
        s = scales()
        res = align_values_values(values(), values(), s, s)
        assert isinstance(res, AlignmentResult)
        assert res.scale_sources == ("target", "target", "target")
        for surv, orig in zip(res.scales, s):
            assert np.all(surv == orig)

    def test_scales_close_after_unit_conversion(self):
        st = scales()
        so = (st[0].to(u.km), st[1], st[2])
        res = align_values_values(values(), values(), st, so)
        assert res.scale_sources == ("target", "target", "target")
        # the target's scale (and unit) survives
        assert res.scales[0].unit == u.R_sun

    def test_misaligned_scale_raises_with_remedy(self):
        st = scales()
        so = (st[0] * 1.5, st[1], st[2])
        with pytest.raises(AlignmentError) as exc:
            align_values_values(values(), values(), st, so)
        assert exc.value.remedy == REMEDY
        assert "pair-average" in str(exc.value)

    def test_size_mismatch_raises(self):
        with pytest.raises(AlignmentError, match="axis r"):
            align_values_values(values(nr=4), values(nr=5), scales(nr=4), scales(nr=5))

    def test_singular_operand_broadcasts_target_scale_survives(self):
        st = scales(4, 3, 2)
        so = scales(4, 1, 2)
        res = align_values_values(values(4, 3, 2), values(4, 1, 2), st, so)
        assert res.scale_sources == ("target", "target", "target")
        assert np.all(res.scales[1] == st[1])

    def test_singular_target_broadcasts_operand_scale_survives(self):
        # field - mean(field, axis=theta): the target is singular in theta.
        st = scales(4, 1, 2)
        so = scales(4, 3, 2)
        res = align_values_values(values(4, 1, 2), values(4, 3, 2), st, so)
        assert res.scale_sources == ("target", "operand", "target")
        assert np.all(res.scales[1] == so[1])

    def test_both_singular_target_survives(self):
        st = scales(4, 1, 2)
        so = scales(4, 1, 2)
        res = align_values_values(values(4, 1, 2), values(4, 1, 2), st, so)
        assert res.scale_sources[1] == "target"

    def test_none_scales_skip_coordinate_check(self):
        # A bare-Array operand has no scales: sizes only.
        st = scales()
        res = align_values_values(values(), values(), st, (None, None, None))
        assert res.scale_sources == ("target", "target", "target")
        assert np.all(res.scales[0] == st[0])

    def test_non_rank3_rejected(self):
        with pytest.raises(AlignmentError, match="rank-3"):
            align_values_values(np.zeros((4, 3)) * u.G, values(), scales(), scales())

    def test_operand_returned_broadcast_ready(self):
        res = align_values_values(
            values(4, 3, 2), values(4, 1, 2), scales(4, 3, 2), scales(4, 1, 2)
        )
        combined = values(4, 3, 2) + res.operand
        assert combined.shape == (4, 3, 2)


# ---------------------------------------------------------------------------
# values vs scale
# ---------------------------------------------------------------------------


class TestValuesScale:
    def test_matching_scale_passes_oriented(self):
        st = scales(4, 3, 2)
        res = align_values_scale(values(4, 3, 2), st, st[0].copy(), axis=0)
        assert res.operand.shape == (4, 1, 1)
        assert res.scale_sources == ("target", "target", "target")
        assert np.broadcast_shapes(res.operand.shape, (4, 3, 2)) == (4, 3, 2)

    def test_unit_converted_scale_passes(self):
        st = scales(4, 3, 2)
        res = align_values_scale(values(4, 3, 2), st, st[0].to(u.km), axis="r")
        assert res.operand.shape == (4, 1, 1)
        # operand data unit is never converted by alignment
        assert res.operand.unit == u.km

    def test_mismatched_coordinates_raise_with_remedy(self):
        st = scales(4, 3, 2)
        other = np.linspace(5.0, 6.0, 3) * u.rad
        with pytest.raises(AlignmentError) as exc:
            align_values_scale(values(4, 3, 2), st, other, axis=1)
        assert exc.value.remedy == REMEDY
        assert "remesh" in str(exc.value)

    def test_wrong_length_raises(self):
        st = scales(4, 3, 2)
        with pytest.raises(AlignmentError):
            align_values_scale(
                values(4, 3, 2), st, np.linspace(1, 2, 5) * u.R_sun, axis=0
            )

    def test_length_one_scale_broadcasts(self):
        st = scales(4, 3, 2)
        res = align_values_scale(
            values(4, 3, 2), st, np.array([99.0]) * u.R_sun, axis=0
        )
        assert res.operand.shape == (1, 1, 1)
        assert res.scale_sources == ("target", "target", "target")

    def test_oriented_operand_scale_accepted(self):
        st = scales(4, 3, 2)
        oriented = st[1].reshape(1, 3, 1)
        res = align_values_scale(values(4, 3, 2), st, oriented, axis="theta")
        assert res.operand.shape == (1, 3, 1)

    def test_singular_target_axis_operand_scale_survives(self):
        st = scales(4, 1, 2)
        op = np.linspace(0.1, 3.0, 3) * u.rad
        res = align_values_scale(values(4, 1, 2), st, op, axis=1)
        assert res.scale_sources[1] == "operand"
        assert np.all(res.scales[1] == op)


# ---------------------------------------------------------------------------
# scale vs scale
# ---------------------------------------------------------------------------


class TestScaleScale:
    def test_equal_length_different_coordinates_passes(self):
        # Comparing two grids is legal: no coordinate check.
        a = np.linspace(1, 2, 5) * u.R_sun
        b = np.linspace(10, 20, 5) * u.R_sun
        res = align_scale_scale(a, b)
        assert np.all(res.operand == b)
        assert res.scale_sources == ("target", "target", "target")

    def test_length_mismatch_raises_with_remedy(self):
        with pytest.raises(AlignmentError) as exc:
            align_scale_scale(
                np.linspace(1, 2, 5) * u.R_sun, np.linspace(1, 2, 4) * u.R_sun
            )
        assert exc.value.remedy == REMEDY

    def test_singular_operand_broadcasts(self):
        res = align_scale_scale(
            np.linspace(1, 2, 5) * u.R_sun, np.array([3.0]) * u.R_sun
        )
        assert res.operand.shape == (1,)

    def test_oriented_target_orients_operand(self):
        target = (np.linspace(1, 2, 5) * u.R_sun).reshape(5, 1, 1)
        operand = np.linspace(10, 20, 5) * u.km
        res = align_scale_scale(target, operand)
        assert res.operand.shape == (5, 1, 1)

    def test_oriented_target_singular_operand(self):
        target = (np.linspace(1, 2, 5) * u.R_sun).reshape(1, 5, 1)
        res = align_scale_scale(target, np.array([1.0]) * u.km)
        assert res.operand.shape == (1, 1, 1)


# ---------------------------------------------------------------------------
# the shape rule
# ---------------------------------------------------------------------------


class TestBroadcastOnto:
    def test_full_3d_operand_onto_1d_scale_target_rejected(self):
        with pytest.raises(AlignmentError) as exc:
            broadcast_onto(values(4, 3, 2), (4,))
        assert exc.value.remedy == REMEDY

    def test_singular_down_operand_onto_scale_target_passes(self):
        op = values(4, 1, 1)
        out = broadcast_onto(op, (4,))
        assert out.shape == (4,)
        assert np.all(out.reshape(4, 1, 1) == op)

    def test_fully_singular_operand_passes(self):
        out = broadcast_onto(values(1, 1, 1), (4,))
        assert np.broadcast_shapes(out.shape, (4,)) == (4,)

    def test_result_may_not_exceed_target(self):
        # An operand longer than a singular target axis would grow the
        # target: rejected (strict onto-target broadcast).
        with pytest.raises(AlignmentError):
            broadcast_onto(np.zeros((4, 3, 2)) * u.G, (4, 1, 2))

    def test_singular_axes_broadcast_within_rank(self):
        out = broadcast_onto(np.zeros((1, 3, 1)) * u.G, (4, 3, 2))
        assert out.shape == (1, 3, 1)

    def test_wrong_length_rejected(self):
        with pytest.raises(AlignmentError):
            broadcast_onto(values(5, 1, 1), (4,))

    def test_1d_operand_onto_leading_scale_axis_is_oriented(self):
        # A bare 1-D Array (not orientation-tagged) of
        # the target scale's length orients onto that axis instead of
        # numpy's trailing-axis broadcasting -- which would otherwise
        # misplace it (an Add(a=ds, a.component=scale_r) against a
        # plain Arange(nr) operand).
        op = np.arange(4.0) * u.G
        out = broadcast_onto(op, (4, 1, 1))
        assert out.shape == (4, 1, 1)
        assert np.all(out.reshape(4) == op)

    def test_1d_operand_onto_middle_scale_axis_is_oriented(self):
        op = np.arange(3.0) * u.G
        out = broadcast_onto(op, (1, 3, 1))
        assert out.shape == (1, 3, 1)
        assert np.all(out.reshape(3) == op)

    def test_1d_operand_already_trailing_still_broadcasts(self):
        # The last-axis case already worked under plain numpy
        # broadcasting; orienting it explicitly changes nothing.
        op = np.arange(2.0) * u.G
        out = broadcast_onto(op, (1, 1, 2))
        assert np.broadcast_shapes(out.shape, (1, 1, 2)) == (1, 1, 2)


# ---------------------------------------------------------------------------
# defaults
# ---------------------------------------------------------------------------


def test_default_rtol_value():
    assert DEFAULT_RTOL == 1e-5


def test_remedy_text_exact():
    assert REMEDY == (
        "slice / vslice to a common window, pair-average the offending "
        "axis, or re-materialize with remesh"
    )


# ---------------------------------------------------------------------------
# remeshed-zero floor and the two failure messages
# ---------------------------------------------------------------------------


class TestRoundOffFloorAndMessages:
    @staticmethod
    def _pair(t_operand):
        from _pva.base.align import align_values_values

        target = u.Quantity(np.ones((2, 3, 4)), u.G)
        operand = u.Quantity(np.ones((2, 3, 4)), u.G)
        r = np.array([1.0, 2.0]) * u.R_sun
        t = np.array([0.0, 1.0, 2.0]) * u.rad
        p = np.array([0.0, 1.0, 2.0, 3.0]) * u.rad
        return align_values_values, target, operand, (r, t, p), (r, t_operand, p)

    def test_values_values_accepts_round_off_next_to_zero(self):
        fn, target, operand, ts, os_ = self._pair(np.array([1e-9, 1.0, 2.0]) * u.rad)
        fn(target, operand, ts, os_)  # no raise

    def test_tolerance_failure_names_deviation_and_tolerance(self):
        fn, target, operand, ts, os_ = self._pair(np.array([0.5, 1.0, 2.0]) * u.rad)
        with pytest.raises(AlignmentError) as info:
            fn(target, operand, ts, os_)
        message = str(info.value)
        assert "sizes agree (3)" in message
        assert "max deviation 0.5 rad at index 0" in message
        assert "tolerance there" in message
        assert "rtol=1e-05" in message

    def test_size_failure_is_reported_as_sizes(self):
        fn, target, operand, ts, _ = self._pair(None)
        from _pva.base.align import align_values_values

        wrong = u.Quantity(np.ones((2, 5, 4)), u.G)
        with pytest.raises(AlignmentError, match="operand size 5 does not align with target size 3"):
            align_values_values(target, wrong, ts, ts)

    def test_scale_mismatch_detail_handles_units_and_lengths(self):
        from _pva.base.align import scale_mismatch_detail

        a = np.array([0.0, 1.0, 2.0]) * u.rad
        assert "lengths 3 vs 2" in scale_mismatch_detail(a, np.array([0.0, 1.0]) * u.rad)
        assert "do not convert" in scale_mismatch_detail(a, np.array([0.0, 1.0, 2.0]) * u.km)
        detail = scale_mismatch_detail(a, np.array([0.0, 1.0, 2.4]) * u.rad, rtol=1e-2)
        assert detail.startswith("max deviation 0.4 rad at index 2")
