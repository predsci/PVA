"""Tests for :mod:`_pva.base.timeaxis` (sequence -> time axis;
``SampleSpec``/``snap_nearest`` -- the Spacecraft generator's
row-selection "time definition").

The table-scale tests use a copy of a handful of real MAS
dump-listing lines (``%06d  <FNORMT elapsed>``, Fortran ``E`` floats)
-- the Desktop file itself
(``~/Desktop/mas_dumps_3d.txt``) is never read at test time.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base.errors import ValidationError
from _pva.base.primitives import TimeStamp, mjd_from_iso
from _pva.base.timeaxis import (
    SampleSpec,
    SNAP_TOLERANCE_DAYS,
    TimeAxis,
    TimeSpec,
    TimeStepNote,
    _HOUR_DAYS,
    from_spec,
    parse_dump_listing,
    select_sequence,
    set_time_param_domains,
    snap_nearest,
    step_note,
)

#: A copy of a few real MAS dump-listing lines (module docstring),
#: including the exponent form that trips up a naive parser.
_REAL_LISTING = """\
# sequence  elapsed (FNORMT)
000001  0.0000000000000000E+000
000002  0.6277894424023355E-002
000003  0.1255578884804671E-001

000004  0.1883368327207007E-001
"""


class TestParseDumpListing:
    def test_parses_real_lines(self):
        table = parse_dump_listing(_REAL_LISTING)
        assert table[1] == pytest.approx(0.0)
        assert table[2] == pytest.approx(0.6277894424023355e-2)
        assert table[3] == pytest.approx(0.1255578884804671e-1)
        assert table[4] == pytest.approx(0.1883368327207007e-1)

    def test_skips_blank_and_comment_lines(self):
        table = parse_dump_listing("# comment\n\n000001  1.0\n")
        assert table == {1: 1.0}

    def test_malformed_line_raises(self):
        with pytest.raises(ValidationError):
            parse_dump_listing("not a listing line\n")

    def test_header_row_above_data_is_skipped(self):
        table = parse_dump_listing("sequence  elapsed\n000001  1.0\n000002  2.0\n")
        assert table == {1: 1.0, 2: 2.0}

    def test_headerless_listing_parses(self):
        text = "002127      5.293421840778456e+03  \n002128      5.295911691126894e+03  \n"
        table = parse_dump_listing(text)
        assert table == {2127: pytest.approx(5293.421840778456), 2128: pytest.approx(5295.911691126894)}

    def test_malformed_line_below_data_raises(self):
        with pytest.raises(ValidationError):
            parse_dump_listing("000001  1.0\nnot a listing line\n")

    def test_empty_listing_raises(self):
        with pytest.raises(ValidationError):
            parse_dump_listing("# only a comment\n")

    def test_bad_float_raises(self):
        with pytest.raises(ValidationError):
            parse_dump_listing("000001  not-a-number\n")


def _spec(**overrides) -> TimeSpec:
    base = {
        "t0": "2024-01-01T00:00:00",
        "scale": "linear",
        "dt": u.Quantity(1.0, "h"),
        "ratio": 2.0,
        "deltas": (),
        "table_path": "",
        "default_unit": u.h,
    }
    base.update(overrides)
    return TimeSpec(**base)


class TestFromSpecLinear:
    def test_basic(self):
        axis = from_spec(_spec(), sequences=(1, 2, 3))
        assert axis.sequences == (1, 2, 3)
        t0 = mjd_from_iso("2024-01-01T00:00:00")
        assert axis.mjd[0] == pytest.approx(t0)
        assert axis.mjd[1] == pytest.approx(t0 + (1 * u.h).to(u.day).value)
        assert axis.mjd[2] == pytest.approx(t0 + (2 * u.h).to(u.day).value)

    def test_non_contiguous_sequences(self):
        axis = from_spec(_spec(), sequences=(1, 3, 10))
        t0 = mjd_from_iso("2024-01-01T00:00:00")
        assert axis.mjd[1] == pytest.approx(t0 + (2 * u.h).to(u.day).value)
        assert axis.mjd[2] == pytest.approx(t0 + (9 * u.h).to(u.day).value)

    def test_axis_anchors_at_first_on_disk_sequence(self):
        axis = from_spec(_spec(), sequences=(5, 6, 7))
        t0 = mjd_from_iso("2024-01-01T00:00:00")
        assert axis.mjd[0] == pytest.approx(t0)
        assert axis.mjd[2] == pytest.approx(t0 + (2 * u.h).to(u.day).value)

    def test_blank_dt_is_zero(self):
        # A single-sequence axis never triggers the strictly-increasing
        # check; a blank dt still resolves to exactly t0.
        axis = from_spec(_spec(dt=None), sequences=(1,))
        assert axis.mjd[0] == pytest.approx(mjd_from_iso("2024-01-01T00:00:00"))

    def test_blank_dt_with_multiple_sequences_collapses_and_raises(self):
        # Every sequence maps to the same instant (dt=0) -- TimeAxis
        # correctly rejects the resulting non-increasing mjd array.
        with pytest.raises(ValidationError):
            from_spec(_spec(dt=None), sequences=(1, 2))


def to_day(q: u.Quantity) -> float:
    return q.to(u.day).value


class TestFromSpecGeometric:
    def test_ratio_one_matches_linear(self):
        axis = from_spec(
            _spec(scale="geometric", ratio=1.0), sequences=(1, 2, 3)
        )
        linear = from_spec(_spec(scale="linear"), sequences=(1, 2, 3))
        for a, b in zip(axis.mjd, linear.mjd):
            assert a == pytest.approx(b)

    def test_geometric_growth(self):
        axis = from_spec(
            _spec(scale="geometric", ratio=2.0), sequences=(1, 2, 3)
        )
        t0 = mjd_from_iso("2024-01-01T00:00:00")
        dt = u.Quantity(1.0, "h")
        # k=0 -> 0; k=1 -> dt; k=2 -> dt*(4-1)/(2-1) = 3*dt
        assert axis.mjd[0] == pytest.approx(t0)
        assert axis.mjd[1] == pytest.approx(t0 + to_day(dt))
        assert axis.mjd[2] == pytest.approx(t0 + to_day(3 * dt))


class TestFromSpecExplicit:
    def test_cumulative_sum(self):
        spec = _spec(scale="explicit", deltas=("1 h", "2 h", "0.5 h"))
        axis = from_spec(spec, sequences=(1, 2, 3, 4))
        t0 = mjd_from_iso("2024-01-01T00:00:00")
        assert axis.mjd[0] == pytest.approx(t0)
        assert axis.mjd[1] == pytest.approx(t0 + to_day(u.Quantity(1.0, "h")))
        assert axis.mjd[2] == pytest.approx(t0 + to_day(u.Quantity(3.0, "h")))
        assert axis.mjd[3] == pytest.approx(t0 + to_day(u.Quantity(3.5, "h")))

    def test_bare_numbers_adopt_default_unit(self):
        spec = _spec(scale="explicit", deltas=("1", "2"), default_unit=u.h)
        axis = from_spec(spec, sequences=(1, 2, 3))
        t0 = mjd_from_iso("2024-01-01T00:00:00")
        assert axis.mjd[1] == pytest.approx(t0 + to_day(u.Quantity(1.0, "h")))
        assert axis.mjd[2] == pytest.approx(t0 + to_day(u.Quantity(3.0, "h")))

    def test_too_few_deltas_raises(self):
        spec = _spec(scale="explicit", deltas=("1 h",))
        with pytest.raises(ValidationError, match="deltas"):
            from_spec(spec, sequences=(1, 2, 3))


class TestFromSpecTable:
    def test_uses_listing_keyed_by_absolute_sequence(self):
        table = parse_dump_listing(_REAL_LISTING)
        spec = _spec(scale="table", table_path="unused-in-from_spec.txt")
        axis = from_spec(spec, sequences=(1, 2, 3, 4), table=table)
        t0 = mjd_from_iso("2024-01-01T00:00:00")
        for seq, elapsed in table.items():
            expected = t0 + to_day(elapsed * u.Unit("FNORMT"))
            idx = axis.sequences.index(seq)
            assert axis.mjd[idx] == pytest.approx(expected)

    def test_rows_without_files_are_ignored(self):
        table = parse_dump_listing(_REAL_LISTING)
        spec = _spec(scale="table")
        axis = from_spec(spec, sequences=(1, 2), table=table)
        assert axis.sequences == (1, 2)

    def test_missing_file_row_raises_naming_sequences(self):
        table = {1: 0.0}
        spec = _spec(scale="table")
        with pytest.raises(ValidationError, match="2"):
            from_spec(spec, sequences=(1, 2), table=table)

    def test_table_mode_uses_absolute_sequences(self):
        table = parse_dump_listing(_REAL_LISTING)
        spec = _spec(scale="table")
        axis_a = from_spec(spec, sequences=(1, 2), table=table)
        axis_b = from_spec(spec, sequences=(2, 3), table=table)
        assert axis_a.mjd[1] == axis_b.mjd[0]


class TestFromSpecWithoutEpoch:
    def test_blank_t0_is_elapsed_only(self):
        axis = from_spec(_spec(t0=None), sequences=(10, 12, 15))
        assert axis.absolute is False
        expected = (0.0, 2 / 24, 5 / 24)
        assert axis.elapsed == pytest.approx(expected)
        assert axis.mjd == pytest.approx(expected)

    def test_empty_string_t0_is_also_blank(self):
        assert from_spec(_spec(t0=""), sequences=(1, 2)).absolute is False

    def test_real_t0_anchors_the_same_elapsed(self):
        blank = from_spec(_spec(t0=None), sequences=(10, 12, 15))
        anchored = from_spec(_spec(), sequences=(10, 12, 15))
        t0 = mjd_from_iso("2024-01-01T00:00:00")
        assert anchored.absolute is True
        assert anchored.elapsed == pytest.approx(blank.elapsed)
        assert anchored.mjd == pytest.approx(tuple(t0 + e for e in blank.elapsed))

    def test_table_elapsed_is_the_listing_code_time_in_days(self):
        table = parse_dump_listing(_REAL_LISTING)
        axis = from_spec(
            _spec(t0=None, scale="table"), sequences=(2, 3, 4), table=table
        )
        assert axis.absolute is False
        for seq, value in zip(axis.sequences, axis.elapsed):
            assert value == pytest.approx(to_day(table[seq] * u.Unit("FNORMT")))
        # Not re-zeroed at the first on-disk sequence.
        assert axis.elapsed[0] > 0.0


class TestSnapSequence:
    def _axis(self) -> TimeAxis:
        return from_spec(_spec(), sequences=(10, 12, 15))

    def test_exact_hit(self):
        assert self._axis().snap_sequence(12) == 12

    def test_gap_snaps_to_nearest(self):
        axis = self._axis()
        assert axis.snap_sequence(14) == 15
        assert axis.snap_sequence(13) == 12

    def test_tie_goes_to_the_lower_sequence(self):
        assert self._axis().snap_sequence(11) == 10

    def test_below_range_raises_naming_the_range(self):
        with pytest.raises(ValueError, match="10..15"):
            self._axis().snap_sequence(9)

    def test_above_range_raises_naming_the_range(self):
        with pytest.raises(ValueError, match="10..15"):
            self._axis().snap_sequence(16)


class TestTimeStepNote:
    def test_one_file(self):
        note = TimeStepNote(
            files=("br002045.h5",), sequence=2045, iso="2024-03-29T14:00"
        )
        assert note.caption() == "br002045.h5 \u00b7 seq 2045 \u00b7 2024-03-29T14:00"
        assert note.short() == "#2045"

    def test_several_quantities_join_basenames(self):
        note = TimeStepNote(
            files=("br2045.h5", "bt2045.h5"), sequence=2045, iso="2024-03-29T14:00"
        )
        assert note.caption() == (
            "br2045.h5, bt2045.h5 \u00b7 seq 2045 \u00b7 2024-03-29T14:00"
        )

    def test_step_note_reads_the_axis_time(self):
        axis = from_spec(_spec(), sequences=(10, 12, 15))
        note = step_note(axis, ["a.h5"], 12)
        assert note.sequence == 12
        assert note.iso == "2024-01-01T02:00:00"
        assert note.elapsed is None

    def test_step_note_without_epoch_shows_elapsed_in_the_unit(self):
        axis = from_spec(_spec(t0=None), sequences=(10, 12, 15))
        note = step_note(axis, ["a.h5"], 12, unit="min")
        assert note.iso is None
        assert note.elapsed == "t = 120 min"
        assert note.caption() == "a.h5 \u00b7 seq 12 \u00b7 t = 120 min"
        assert step_note(axis, ["a.h5"], 12).elapsed == f"t = {2 / 24:g} d"

    def test_caption_joins_iso_then_elapsed(self):
        note = TimeStepNote(
            files=("a.h5",), sequence=1, iso="2024-01-01T00:00", elapsed="t = 1 h"
        )
        assert note.caption() == "a.h5 \u00b7 seq 1 \u00b7 2024-01-01T00:00 \u00b7 t = 1 h"


class TestIndexOfElapsed:
    def _axis(self) -> TimeAxis:
        # elapsed (days): 0, 2/24, 5/24
        return from_spec(_spec(), sequences=(10, 12, 15))

    def test_nearest(self):
        axis = self._axis()
        assert axis.index_of_elapsed(1.1 / 24) == 1
        assert axis.index_of_elapsed(0.9 / 24) == 0
        assert axis.index_of_elapsed(4.0 / 24) == 2

    def test_tie_goes_to_the_lower_position(self):
        axis = TimeAxis((1, 2), (0.0, 2.0))
        assert axis.index_of_elapsed(1.0) == 0

    def test_clamps_at_both_ends(self):
        axis = self._axis()
        assert axis.index_of_elapsed(-5.0) == 0
        assert axis.index_of_elapsed(99.0) == 2

    def test_single_sequence(self):
        assert TimeAxis((7,), (3.0,)).index_of_elapsed(100.0) == 0


class TestSelectSequence:
    def _axis(self) -> TimeAxis:
        return from_spec(_spec(), sequences=(10, 12, 15))

    def test_blank_index_selects_first(self):
        assert select_sequence(self._axis(), mode="index", index=None, iso=None) == 10

    def test_index_snaps_and_ties_lower(self):
        axis = self._axis()
        assert select_sequence(axis, mode="index", index=12, iso=None) == 12
        assert select_sequence(axis, mode="index", index=11, iso=None) == 10
        assert select_sequence(axis, mode="index", index=14, iso=None) == 15
        assert select_sequence(axis, mode="index", index=13, iso=None) == 12

    def test_index_outside_range_names_the_range(self):
        with pytest.raises(ValueError, match="time_index 16 outside 10..15"):
            select_sequence(self._axis(), mode="index", index=16, iso=None)

    def test_value_picks_nearest(self):
        axis = self._axis()
        # hours 0, 2, 5 past t0
        assert select_sequence(axis, mode="value", index=None, iso="2024-01-01T00:59:00") == 10
        assert select_sequence(axis, mode="value", index=None, iso="2024-01-01T01:01:00") == 12
        assert select_sequence(axis, mode="value", index=None, iso="2024-01-01T02:00:00") == 12
        assert select_sequence(axis, mode="value", index=None, iso="2030-01-01T00:00:00") == 15

    def test_value_blank_fails(self):
        with pytest.raises(ValueError, match="time is blank"):
            select_sequence(self._axis(), mode="value", index=None, iso="")

    def test_elapsed_picks_nearest(self):
        axis = self._axis()
        # elapsed days: 0, 2/24, 5/24
        pick = lambda days: select_sequence(  # noqa: E731
            axis, mode="elapsed", index=None, iso=None, elapsed=days
        )
        assert pick(1.1 / 24) == 12
        assert pick(0.9 / 24) == 10
        assert pick(2 / 24) == 12
        assert pick(100.0) == 15

    def test_elapsed_blank_names_time_value(self):
        with pytest.raises(ValueError, match="time_value is blank"):
            select_sequence(self._axis(), mode="elapsed", index=None, iso=None)

    def test_value_on_an_axis_without_epoch_names_t0(self):
        axis = from_spec(_spec(t0=None), sequences=(10, 12, 15))
        with pytest.raises(ValueError, match="t0 is blank"):
            select_sequence(
                axis, mode="value", index=None, iso="2024-01-01T00:00:00"
            )

    def test_index_and_elapsed_work_without_epoch(self):
        axis = from_spec(_spec(t0=None), sequences=(10, 12, 15))
        assert select_sequence(axis, mode="index", index=12, iso=None) == 12
        assert (
            select_sequence(axis, mode="elapsed", index=None, iso=None, elapsed=5 / 24)
            == 15
        )


class TestSetTimeParamDomains:
    def _params(self):
        from _pva.base.nodes.readers import MASFileNode

        return MASFileNode().params

    def test_absolute_axis_sets_date_and_time_value(self):
        params = self._params()
        axis = from_spec(_spec(dt=u.Quantity(1.0, "FNORMT")), sequences=(1, 2, 3))
        set_time_param_domains(params, axis)
        assert params["time"].minimum == "2024-01-01T00:00:00"
        assert params["time"].derived == params["time"].minimum
        value = params["time_value"]
        assert value.unit == "FNORMT"
        assert value.minimum == pytest.approx(0.0)
        assert value.maximum == pytest.approx(2.0)
        assert value.derived == pytest.approx(0.0)

    def test_unit_change_rederives_in_the_new_unit(self):
        params = self._params()
        axis = from_spec(_spec(dt=u.Quantity(1.0, "h")), sequences=(1, 2, 3))
        params["time_value"].set_unit("h")
        set_time_param_domains(params, axis)
        assert params["time_value"].minimum == pytest.approx(0.0)
        assert params["time_value"].maximum == pytest.approx(2.0)

    def test_axis_without_epoch_clears_date_but_keeps_time_value(self):
        params = self._params()
        set_time_param_domains(
            params, from_spec(_spec(), sequences=(1, 2, 3))
        )
        assert params["time"].minimum is not None
        axis = from_spec(_spec(t0=None, dt=u.Quantity(1.0, "FNORMT")), sequences=(1, 2, 3))
        set_time_param_domains(params, axis)
        assert params["time"].minimum is None
        assert params["time"].maximum is None
        assert params["time"].derived is None
        assert params["time_value"].maximum == pytest.approx(2.0)
        assert params["time_value"].derived == pytest.approx(0.0)


class TestTimeAxisNeighbours:
    def _axis(self) -> TimeAxis:
        return from_spec(_spec(), sequences=(1, 2, 3, 4))

    def test_exact_hit(self):
        axis = self._axis()
        seq_lo, seq_hi, w = axis.neighbors(axis.mjd[1])
        assert (seq_lo, seq_hi, w) == (2, 2, 0.0)

    def test_interior_interpolation(self):
        axis = self._axis()
        mid = (axis.mjd[1] + axis.mjd[2]) / 2
        seq_lo, seq_hi, w = axis.neighbors(mid)
        assert (seq_lo, seq_hi) == (2, 3)
        assert w == pytest.approx(0.5)

    def test_clamps_before_start(self):
        axis = self._axis()
        seq_lo, seq_hi, w = axis.neighbors(axis.mjd[0] - 10)
        assert (seq_lo, seq_hi, w) == (1, 1, 0.0)

    def test_clamps_after_end(self):
        axis = self._axis()
        seq_lo, seq_hi, w = axis.neighbors(axis.mjd[-1] + 10)
        assert (seq_lo, seq_hi, w) == (4, 4, 0.0)

    def test_nearest_picks_closer_side(self):
        axis = self._axis()
        # 90% of the way from seq 2 to seq 3 -> nearer seq 3.
        mjd = axis.mjd[1] + 0.9 * (axis.mjd[2] - axis.mjd[1])
        stamp = axis.nearest(mjd)
        assert isinstance(stamp, TimeStamp)
        assert stamp.index == 3

    def test_stamp_index_is_ondisk_sequence(self):
        axis = self._axis()
        stamp = axis.stamp(2)
        assert stamp.index == axis.sequences[2]
        assert stamp.mjd == axis.mjd[2]


class TestTimeAxisConstruction:
    def test_requires_strictly_increasing_mjd(self):
        with pytest.raises(ValidationError):
            TimeAxis(sequences=(1, 2), mjd=(1.0, 1.0))

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValidationError):
            TimeAxis(sequences=(1, 2, 3), mjd=(1.0, 2.0))

    def test_positional_pair_derives_elapsed(self):
        axis = TimeAxis((1, 2, 3), (10.0, 10.5, 12.0))
        assert axis.elapsed == (0.0, 0.5, 2.0)
        assert axis.absolute is True

    def test_elapsed_length_and_order_are_validated(self):
        with pytest.raises(ValidationError):
            TimeAxis((1, 2), (1.0, 2.0), elapsed=(0.0,))
        with pytest.raises(ValidationError):
            TimeAxis((1, 2), (1.0, 2.0), elapsed=(1.0, 1.0))


# ---------------------------------------------------------------------------
# SampleSpec / snap_nearest
# ---------------------------------------------------------------------------


class TestSampleSpecValidation:
    def test_all_needs_nothing_extra(self):
        spec = SampleSpec(t0=None, t1=None, sampling="all")
        assert spec.sampling == "all"

    def test_unknown_sampling_raises(self):
        with pytest.raises(ValidationError, match="unknown sampling"):
            SampleSpec(t0=None, t1=None, sampling="bogus")

    @pytest.mark.parametrize("sampling", ["linspace", "geomspace"])
    def test_n_required_and_at_least_two(self, sampling):
        with pytest.raises(ValidationError, match="n >= 2"):
            SampleSpec(t0=None, t1=None, sampling=sampling)
        with pytest.raises(ValidationError, match="n >= 2"):
            SampleSpec(t0=None, t1=None, sampling=sampling, n=1)
        SampleSpec(t0=None, t1=None, sampling=sampling, n=2)  # ok

    def test_explicit_requires_at_least_one_time(self):
        with pytest.raises(ValidationError, match="explicit"):
            SampleSpec(t0=None, t1=None, sampling="explicit")

    def test_explicit_malformed_iso_names_the_entry(self):
        with pytest.raises(ValidationError, match="not-a-time"):
            SampleSpec(
                t0=None,
                t1=None,
                sampling="explicit",
                times=("2024-01-01T00:00:00", "not-a-time"),
            )


class TestSampleSpecWindow:
    def test_all_returns_t0_t1_verbatim(self):
        spec = SampleSpec(t0="2024-01-01T00:00:00", t1="2024-01-02T00:00:00", sampling="all")
        assert spec.window() == ("2024-01-01T00:00:00", "2024-01-02T00:00:00")

    def test_linspace_returns_t0_t1_verbatim(self):
        spec = SampleSpec(
            t0="2024-01-01T00:00:00", t1="2024-01-02T00:00:00", sampling="linspace", n=3
        )
        assert spec.window() == ("2024-01-01T00:00:00", "2024-01-02T00:00:00")

    def test_explicit_floors_and_ceils_to_the_hour(self):
        spec = SampleSpec(
            t0=None,
            t1=None,
            sampling="explicit",
            times=("2024-01-01T02:15:00", "2024-01-01T05:50:00"),
        )
        lo, hi = spec.window()
        assert lo == "2024-01-01T02:00:00"
        assert hi == "2024-01-01T06:00:00"

    def test_explicit_exact_hours_are_unchanged(self):
        spec = SampleSpec(
            t0=None,
            t1=None,
            sampling="explicit",
            times=("2024-01-01T02:00:00", "2024-01-01T05:00:00"),
        )
        assert spec.window() == ("2024-01-01T02:00:00", "2024-01-01T05:00:00")


class TestSampleSpecRequestedMjd:
    def test_all_returns_none(self):
        spec = SampleSpec(t0=None, t1=None, sampling="all")
        assert spec.requested_mjd(60000.0, 60001.0) is None

    def test_linspace_endpoints_exact(self):
        spec = SampleSpec(t0=None, t1=None, sampling="linspace", n=5)
        req = spec.requested_mjd(60000.0, 60005.0)
        assert req[0] == pytest.approx(60000.0)
        assert req[-1] == pytest.approx(60005.0)
        assert len(req) == 5

    def test_geomspace_first_is_lo_second_is_about_an_hour_later(self):
        spec = SampleSpec(t0=None, t1=None, sampling="geomspace", n=5)
        lo, hi = 60000.0, 60000.0 + 10.0
        req = spec.requested_mjd(lo, hi)
        assert req[0] == pytest.approx(lo)
        assert req[1] == pytest.approx(lo + _HOUR_DAYS)
        assert np.all(np.diff(req) > 0)  # strictly increasing

    def test_explicit_returns_the_parsed_times(self):
        spec = SampleSpec(
            t0=None,
            t1=None,
            sampling="explicit",
            times=("2024-01-01T00:00:00", "2024-01-01T02:00:00"),
        )
        req = spec.requested_mjd(0.0, 0.0)  # ignored for 'explicit'
        expected = [mjd_from_iso("2024-01-01T00:00:00"), mjd_from_iso("2024-01-01T02:00:00")]
        np.testing.assert_allclose(req, expected)


class TestSnapNearest:
    def _axis(self) -> np.ndarray:
        # Six hourly rows, matching the Spacecraft engine's fake fixture.
        base = mjd_from_iso("2024-01-01T00:00:00")
        return base + np.arange(6) / 24.0

    def test_exact_hits_are_unique_sorted(self):
        axis = self._axis()
        result = snap_nearest(axis, np.array([axis[0], axis[3], axis[5]]))
        np.testing.assert_array_equal(result.indices, [0, 3, 5])
        assert result.dropped == ()
        assert result.collapsed == 0

    def test_tie_breaks_to_the_earlier_row(self):
        axis = self._axis()
        midpoint = (axis[2] + axis[3]) / 2.0
        result = snap_nearest(axis, np.array([midpoint]))
        np.testing.assert_array_equal(result.indices, [2])

    def test_drops_a_request_beyond_tolerance(self):
        axis = self._axis()
        far = axis[-1] + 10 * SNAP_TOLERANCE_DAYS
        result = snap_nearest(axis, np.array([axis[0], far]))
        np.testing.assert_array_equal(result.indices, [0])
        assert result.dropped == (pytest.approx(far),)

    def test_collapses_duplicate_requests(self):
        axis = self._axis()
        result = snap_nearest(axis, np.array([axis[1], axis[1] + 1e-6, axis[1] - 1e-6]))
        np.testing.assert_array_equal(result.indices, [1])
        assert result.collapsed == 2

    def test_clamps_at_the_ends(self):
        axis = self._axis()
        result = snap_nearest(axis, np.array([axis[0] - SNAP_TOLERANCE_DAYS / 2]))
        np.testing.assert_array_equal(result.indices, [0])
