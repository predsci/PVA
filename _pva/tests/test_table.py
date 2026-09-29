"""Tests for the Table engine: a flat point table over CSV / DAT / HDF,
no grid involved."""

from __future__ import annotations

import os
from pathlib import Path

import astropy.units as u
import h5py
import numpy as np
import pytest
from astropy.table import MaskedColumn, Table
from astropy.time import Time

from _pva.base import StackDataset
from _pva.base import EngineError
from _pva.base.engines.table import FORMATS, FRAMES, TABLE_FORMATS, TableEngine
from _pva.base.nodes.readers import TableCSVNode, TableDATNode


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def csv_with_header(tmp_path: Path) -> Path:
    path = tmp_path / "t.csv"
    path.write_text("r,t,p,val,extra\n1,0.1,0.2,10,100\n2,0.3,0.4,20,200\n3,0.5,0.6,30,300\n")
    return path


@pytest.fixture()
def csv_no_header(tmp_path: Path) -> Path:
    path = tmp_path / "t_noheader.csv"
    path.write_text("1,0.1,0.2,10\n2,0.3,0.4,20\n")
    return path


@pytest.fixture()
def dat_with_header(tmp_path: Path) -> Path:
    path = tmp_path / "t.dat"
    path.write_text("x y z v\n1 0 0 5\n0 1 0 6\n0 0 1 7\n")
    return path


@pytest.fixture()
def dat_no_header(tmp_path: Path) -> Path:
    path = tmp_path / "t_noheader.dat"
    path.write_text("1 0 0 5\n0 1 0 6\n")
    return path


@pytest.fixture()
def fixed_width_iso(tmp_path: Path) -> Path:
    """A ``|``-delimited fixed-width table (astropy's own writer, house
    style: leading/trailing ``|``) with an ISO ``time`` column and a
    ``True``/``False`` flag column that is not numeric."""
    path = tmp_path / "fixed_width_iso.dat"
    table = Table()
    table["time"] = [
        "2024-01-01T00:00:00.000000",
        "2024-01-01T01:30:00.000000",
        "2024-01-01T03:00:00.500000",
    ]
    table["r"] = [1.0, 2.0, 3.0]
    table["t"] = [0.1, 0.2, 0.3]
    table["p"] = [0.2, 0.3, 0.4]
    table["val"] = [10.0, 20.0, 30.0]
    table["flag"] = ["True", "False", "True"]
    table.write(path, format="ascii.fixed_width", overwrite=True)
    return path


@pytest.fixture()
def csv_iso(tmp_path: Path) -> Path:
    """A CSV table with an ISO ``time`` column."""
    path = tmp_path / "iso.csv"
    path.write_text(
        "r,t,p,val,tm\n"
        "1,0.1,0.2,10,2024-01-01T00:00:00.000\n"
        "2,0.3,0.4,20,2024-01-01T01:00:00.000\n"
        "3,0.5,0.6,30,2024-01-01T02:00:00.000\n"
    )
    return path


@pytest.fixture()
def hdf_table(tmp_path: Path) -> Path:
    path = tmp_path / "t.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("r", data=np.array([1.0, 2.0, 3.0]))
        f.create_dataset("t", data=np.array([0.1, 0.2, 0.3]))
        f.create_dataset("p", data=np.array([0.5, 0.6, 0.7]))
        f.create_dataset("val", data=np.array([10.0, 20.0, 30.0]))
        f.create_dataset("time", data=np.array([100.0, 200.0, 300.0]))
    return path


# ---------------------------------------------------------------------------
# Format/frame validation
# ---------------------------------------------------------------------------


class TestTableEngineConstruction:
    def test_formats_and_frames(self):
        assert FORMATS == ("csv", "dat", "hdf")
        assert FRAMES == ("rtp", "xyz")

    def test_unknown_format_raises(self, csv_with_header):
        with pytest.raises(EngineError, match="format"):
            TableEngine(csv_with_header, format="bogus")

    def test_unknown_frame_raises(self, csv_with_header):
        with pytest.raises(EngineError, match="frame"):
            TableEngine(csv_with_header, format="csv", frame="bogus")


# ---------------------------------------------------------------------------
# columns() / build()
# ---------------------------------------------------------------------------


class TestColumns:
    def test_csv_header_columns(self, csv_with_header):
        engine = TableEngine(csv_with_header, format="csv")
        assert engine.columns() == ("r", "t", "p", "val", "extra")

    def test_csv_no_header_synthesizes_c0_cn(self, csv_no_header):
        engine = TableEngine(csv_no_header, format="csv", header=False)
        assert engine.columns() == ("c0", "c1", "c2", "c3")

    def test_dat_header_columns(self, dat_with_header):
        engine = TableEngine(dat_with_header, format="dat")
        assert engine.columns() == ("x", "y", "z", "v")

    def test_dat_no_header_synthesizes_c0_cn(self, dat_no_header):
        engine = TableEngine(dat_no_header, format="dat", header=False)
        assert engine.columns() == ("c0", "c1", "c2", "c3")

    def test_hdf_columns(self, hdf_table):
        engine = TableEngine(hdf_table, format="hdf")
        assert set(engine.columns()) == {"r", "t", "p", "val", "time"}

    def test_build_missing_file_raises(self, tmp_path):
        engine = TableEngine(tmp_path / "nope.csv", format="csv")
        with pytest.raises(EngineError, match="not found"):
            engine.build()

    def test_malformed_csv_raises(self, tmp_path):
        import contextlib

        path = tmp_path / "bad.csv"
        path.write_bytes(b"\x00\x01\x02not,a,csv\n\x00")
        engine = TableEngine(path, format="csv")
        # Either parses (garbage columns) or raises EngineError -- must
        # not raise anything else.
        with contextlib.suppress(EngineError):
            engine.columns()


# ---------------------------------------------------------------------------
# call("readall")
# ---------------------------------------------------------------------------


class TestReadAll:
    def test_csv_rtp_frame(self, csv_with_header):
        engine = TableEngine(
            csv_with_header,
            format="csv",
            frame="rtp",
            coords=("r", "t", "p"),
            values=("val",),
        )
        out = engine.call("readall")
        assert isinstance(out, StackDataset)
        np.testing.assert_allclose(out.r.value, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(out.t.value, [0.1, 0.3, 0.5])
        np.testing.assert_allclose(out.p.value, [0.2, 0.4, 0.6])
        assert out.r.unit == u.R_sun
        assert out.t.unit == u.rad
        np.testing.assert_allclose(out.values["val"].value, [10.0, 20.0, 30.0])

    def test_csv_no_header_c0_cn_values(self, csv_no_header):
        engine = TableEngine(
            csv_no_header,
            format="csv",
            header=False,
            coords=("c0", "c1", "c2"),
            values=("c3",),
        )
        out = engine.call("readall")
        np.testing.assert_allclose(out.values["c3"].value, [10.0, 20.0])

    def test_dat_xyz_frame_converts_to_rtp(self, dat_with_header):
        engine = TableEngine(
            dat_with_header,
            format="dat",
            frame="xyz",
            coords=("x", "y", "z"),
            values=("v",),
        )
        out = engine.call("readall")
        # (1,0,0) -> r=1, theta=pi/2, phi=0
        np.testing.assert_allclose(out.r.value[0], 1.0)
        np.testing.assert_allclose(out.t.value[0], np.pi / 2.0)
        np.testing.assert_allclose(out.p.value[0], 0.0)
        # (0,1,0) -> phi = pi/2
        np.testing.assert_allclose(out.p.value[1], np.pi / 2.0)

    def test_hdf_columns_and_time(self, hdf_table):
        engine = TableEngine(
            hdf_table,
            format="hdf",
            coords=("r", "t", "p"),
            values=("val",),
            time="time",
        )
        out = engine.call("readall")
        np.testing.assert_allclose(out.r.value, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(out.values["val"].value, [10.0, 20.0, 30.0])
        # 'time' attaches as the stack's time scale
        # (not a value array) -- blank t0 takes the column verbatim as
        # absolute MJD in the default time_unit ('d').
        assert "time" not in out.values
        np.testing.assert_allclose(out.time.value, [100.0, 200.0, 300.0])
        assert out.time.unit == u.day

    def test_unit_attaches_to_values_only(self, hdf_table):
        # The general 'unit' governs value columns only --
        # 'time' is governed by its own time_unit/t0 instead.
        engine = TableEngine(
            hdf_table,
            format="hdf",
            coords=("r", "t", "p"),
            values=("val",),
            time="time",
            unit="G",
        )
        out = engine.call("readall")
        assert out.values["val"].unit == u.G
        assert out.time.unit == u.day

    def test_time_unit_hours_with_t0_offsets_from_origin(self, hdf_table):
        # A set t0 takes the column as elapsed time (here, hours)
        # past that origin -- mjd(t0) + col * time_unit.
        engine = TableEngine(
            hdf_table,
            format="hdf",
            coords=("r", "t", "p"),
            values=("val",),
            time="time",
            time_unit="h",
            t0="2020-01-01T00:00:00",
        )
        out = engine.call("readall")
        from _pva.base.primitives import mjd_from_iso

        expected = mjd_from_iso("2020-01-01T00:00:00") + np.array(
            [100.0, 200.0, 300.0]
        ) / 24.0
        np.testing.assert_allclose(out.time.value, expected)

    def test_non_monotonic_time_column_raises_naming_it(self, tmp_path):
        path = tmp_path / "nonmono.csv"
        path.write_text(
            "r,t,p,tm\n1,0.1,0.2,0\n2,0.3,0.4,5\n3,0.5,0.6,2\n"
        )
        engine = TableEngine(
            path, format="csv", coords=("r", "t", "p"), time="tm"
        )
        with pytest.raises(EngineError, match="'tm'.*not strictly increasing"):
            engine.call("readall")

    def test_unconfigured_coords_raise(self, csv_with_header):
        engine = TableEngine(csv_with_header, format="csv")
        with pytest.raises(EngineError, match="not configured"):
            engine.call("readall")

    def test_configured_column_missing_from_file_names_it(self, csv_with_header):
        # A configured coordinate/value column that does not exist in
        # the actual file raises a node-scoped EngineError naming the
        # column, not a raw KeyError.
        engine = TableEngine(
            csv_with_header,
            format="csv",
            coords=("r", "t", "p"),
            values=("nope",),
        )
        with pytest.raises(EngineError, match="nope"):
            engine.call("readall")

    def test_unequal_lengths_raise(self, tmp_path):
        path = tmp_path / "ragged.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("r", data=np.array([1.0, 2.0, 3.0]))
            f.create_dataset("t", data=np.array([0.1, 0.2]))
            f.create_dataset("p", data=np.array([0.5, 0.6, 0.7]))
        engine = TableEngine(path, format="hdf", coords=("r", "t", "p"))
        with pytest.raises(EngineError, match="mismatched lengths"):
            engine.call("readall")

    def test_only_readall_supported(self, csv_with_header):
        engine = TableEngine(
            csv_with_header, format="csv", coords=("r", "t", "p"), values=("val",)
        )
        with pytest.raises(EngineError, match="readall"):
            engine.call("slice")

    def test_unknown_kwargs_raise(self, csv_with_header):
        engine = TableEngine(
            csv_with_header, format="csv", coords=("r", "t", "p"), values=("val",)
        )
        with pytest.raises(EngineError, match="unknown parameters"):
            engine.call("readall", bogus=1)


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


class TestLifecycle:
    def test_dispose_drops_cache_and_rebuilds(self, csv_with_header):
        engine = TableEngine(csv_with_header, format="csv")
        engine.build()
        assert engine.built
        engine.dispose()
        assert not engine.built
        engine.dispose()  # safe twice
        assert engine.columns() == ("r", "t", "p", "val", "extra")

    def test_subtype_is_reader(self):
        assert TableEngine.subtype == "reader"

    def test_repr(self, csv_with_header):
        engine = TableEngine(csv_with_header, format="csv")
        assert "TableEngine" in repr(engine)
        assert "csv" in repr(engine)


# ---------------------------------------------------------------------------
# table_format choice
# ---------------------------------------------------------------------------


class TestTableFormatChoice:
    def test_table_formats_domain(self):
        assert TABLE_FORMATS == ("auto", "basic", "csv", "fixed_width")

    def test_unknown_table_format_raises(self, csv_with_header):
        with pytest.raises(EngineError, match="table_format"):
            TableEngine(csv_with_header, format="csv", table_format="bogus")

    def test_fixed_width_header_gives_columns(self, fixed_width_iso):
        # No column-start/end hints given: the header row alone gives
        # every column name and width.
        engine = TableEngine(
            fixed_width_iso, format="dat", table_format="fixed_width"
        )
        assert engine.columns() == ("time", "r", "t", "p", "val", "flag")

    def test_fixed_width_explicit(self, fixed_width_iso):
        # table_format explicitly selected: the full materialization
        # (not just the column listing) parses correctly.
        engine = TableEngine(
            fixed_width_iso,
            format="dat",
            table_format="fixed_width",
            coords=("r", "t", "p"),
            values=("val",),
        )
        out = engine.call("readall")
        np.testing.assert_allclose(out.r.value, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(out.values["val"].value, [10.0, 20.0, 30.0])

    def test_basic_still_default_behavior_for_whitespace_tables(self, dat_with_header):
        default_engine = TableEngine(dat_with_header, format="dat")
        basic_engine = TableEngine(dat_with_header, format="dat", table_format="basic")
        assert (
            default_engine.columns() == basic_engine.columns() == ("x", "y", "z", "v")
        )


# ---------------------------------------------------------------------------
# 'auto' table_format: the first-non-blank-line '|' peek
# ---------------------------------------------------------------------------


class TestAutoTableFormatPeek:
    def test_auto_detects_pipe_delimited_as_fixed_width(self, fixed_width_iso):
        engine = TableEngine(fixed_width_iso, format="dat", table_format="auto")
        assert engine.columns() == ("time", "r", "t", "p", "val", "flag")

    def test_auto_on_whitespace_delimited_file(self, dat_with_header):
        engine = TableEngine(dat_with_header, format="dat", table_format="auto")
        assert engine.columns() == ("x", "y", "z", "v")

    def test_auto_on_tab_delimited_file(self, tmp_path):
        path = tmp_path / "tabbed.dat"
        path.write_text("x\ty\tz\tv\n1\t0\t0\t5\n0\t1\t0\t6\n0\t0\t1\t7\n")
        engine = TableEngine(path, format="dat", table_format="auto")
        assert engine.columns() == ("x", "y", "z", "v")

    def test_auto_on_comma_delimited_file(self, csv_with_header):
        engine = TableEngine(csv_with_header, format="dat", table_format="auto")
        assert engine.columns() == ("r", "t", "p", "val", "extra")


# ---------------------------------------------------------------------------
# ISO time columns
# ---------------------------------------------------------------------------


class TestIsoTimeColumn:
    def test_iso_time_column_to_mjd(self, fixed_width_iso):
        engine = TableEngine(
            fixed_width_iso,
            format="dat",
            table_format="fixed_width",
            coords=("r", "t", "p"),
            values=("val",),
            time="time",
        )
        out = engine.call("readall")
        expected = Time(
            [
                "2024-01-01T00:00:00.000000",
                "2024-01-01T01:30:00.000000",
                "2024-01-01T03:00:00.500000",
            ],
            scale="utc",
        ).mjd
        np.testing.assert_allclose(out.time.value, expected)
        assert out.time.unit == u.day

    def test_iso_time_column_to_mjd_csv(self, csv_iso):
        engine = TableEngine(
            csv_iso,
            format="csv",
            coords=("r", "t", "p"),
            values=("val",),
            time="tm",
        )
        out = engine.call("readall")
        expected = Time(
            [
                "2024-01-01T00:00:00.000",
                "2024-01-01T01:00:00.000",
                "2024-01-01T02:00:00.000",
            ],
            scale="utc",
        ).mjd
        np.testing.assert_allclose(out.time.value, expected)

    def test_iso_time_ignores_unit_and_origin(self, fixed_width_iso):
        plain = TableEngine(
            fixed_width_iso,
            format="dat",
            table_format="fixed_width",
            coords=("r", "t", "p"),
            values=("val",),
            time="time",
        ).call("readall")
        with_unit = TableEngine(
            fixed_width_iso,
            format="dat",
            table_format="fixed_width",
            coords=("r", "t", "p"),
            values=("val",),
            time="time",
            time_unit="h",
            t0="2020-01-01T00:00:00",
        ).call("readall")
        np.testing.assert_allclose(plain.time.value, with_unit.time.value)

    def test_iso_time_mixed_separators_normalizes_to_t(self, tmp_path):
        # A column mixing the 'T' and space separators between rows
        # fails astropy's own format guess outright (each entry's
        # first space normalizes to 'T' before parsing, class
        # docstring, so the whole column parses uniformly).
        path = tmp_path / "mixed_sep.csv"
        path.write_text(
            "r,t,p,tm\n"
            "1,0.1,0.2,2024-01-01T00:00:00\n"
            "2,0.3,0.4,2024-01-01 01:00:00\n"
            "3,0.5,0.6,2024-01-01T02:00:00\n"
        )
        engine = TableEngine(path, format="csv", coords=("r", "t", "p"), time="tm")
        out = engine.call("readall")
        expected = Time(
            [
                "2024-01-01T00:00:00",
                "2024-01-01T01:00:00",
                "2024-01-01T02:00:00",
            ],
            scale="utc",
        ).mjd
        np.testing.assert_allclose(out.time.value, expected)

    def test_iso_time_blank_entry_raises(self, tmp_path):
        path = tmp_path / "blank_time.csv"
        path.write_text("r,t,p,tm\n1,0.1,0.2,2024-01-01T00:00:00\n2,0.3,0.4,\n")
        engine = TableEngine(path, format="csv", coords=("r", "t", "p"), time="tm")
        with pytest.raises(EngineError, match="blank entries"):
            engine.call("readall")

    def test_string_value_column_errors_clearly(self, fixed_width_iso):
        engine = TableEngine(
            fixed_width_iso,
            format="dat",
            table_format="fixed_width",
            coords=("r", "t", "p"),
            values=("flag",),
        )
        with pytest.raises(EngineError, match="flag"):
            engine.call("readall")


# ---------------------------------------------------------------------------
# Masked int/uint/bool columns (astropy raises on filled(nan) in place)
# ---------------------------------------------------------------------------


class TestMaskedNumericColumns:
    def test_masked_to_plain_int_column_fills_nan(self):
        engine = TableEngine(Path("unused.csv"), format="csv")
        col = MaskedColumn([5, 7], mask=[False, True], dtype=np.int64)
        out = engine._masked_to_plain(col)
        assert out[0] == 5.0
        assert np.isnan(out[1])

    def test_masked_to_plain_bool_column_fills_nan(self):
        engine = TableEngine(Path("unused.csv"), format="csv")
        col = MaskedColumn([True, False], mask=[False, True], dtype=bool)
        out = engine._masked_to_plain(col)
        assert out[0] == 1.0
        assert np.isnan(out[1])

    def _engine_with_injected_table(self, tmp_path, table, **kwargs):
        # A real (placeholder) file only satisfies the exists() check
        # -- the hand-built table with masked int/bool columns is
        # injected directly, bypassing the ascii parser (which cannot
        # itself produce a masked bool column, astropy's ascii readers
        # infer only int/float/str).
        path = tmp_path / "placeholder.csv"
        path.write_text("r,t,p\n1,0.1,0.2\n2,0.3,0.4\n")
        engine = TableEngine(path, format="csv", coords=("r", "t", "p"), **kwargs)
        engine._table = table
        return engine

    def test_unselected_masked_int_and_bool_columns_still_read(self, tmp_path):
        table = Table(
            {
                "r": [1.0, 2.0],
                "t": [0.1, 0.3],
                "p": [0.2, 0.4],
                "ival": MaskedColumn([5, 7], mask=[False, True], dtype=np.int64),
                "bval": MaskedColumn([True, False], mask=[False, True], dtype=bool),
            }
        )
        engine = self._engine_with_injected_table(tmp_path, table)
        out = engine.call("readall")
        np.testing.assert_allclose(out.r.value, [1.0, 2.0])

    def test_selected_masked_int_column_yields_nan(self, tmp_path):
        table = Table(
            {
                "r": [1.0, 2.0],
                "t": [0.1, 0.3],
                "p": [0.2, 0.4],
                "ival": MaskedColumn([5, 7], mask=[False, True], dtype=np.int64),
            }
        )
        engine = self._engine_with_injected_table(
            tmp_path, table, values=("ival",)
        )
        out = engine.call("readall")
        assert out.values["ival"].value[0] == 5.0
        assert np.isnan(out.values["ival"].value[1])

    def test_selected_masked_bool_column_yields_nan(self, tmp_path):
        table = Table(
            {
                "r": [1.0, 2.0],
                "t": [0.1, 0.3],
                "p": [0.2, 0.4],
                "bval": MaskedColumn([True, False], mask=[False, True], dtype=bool),
            }
        )
        engine = self._engine_with_injected_table(
            tmp_path, table, values=("bval",)
        )
        out = engine.call("readall")
        assert out.values["bval"].value[0] == 1.0
        assert np.isnan(out.values["bval"].value[1])


# ---------------------------------------------------------------------------
# Node: table_format param
# ---------------------------------------------------------------------------


class TestTableFormatNodeParam:
    def test_table_format_param_forwarded(self, tmp_path):
        path = tmp_path / "t.csv"
        path.write_text("r,t,p,val\n1,0.1,0.2,10\n2,0.3,0.4,20\n")

        csv_node = TableCSVNode()
        assert csv_node.params["table_format"].value == "csv"
        dat_node = TableDATNode()
        assert dat_node.params["table_format"].value == "auto"

        csv_node.params.set("path", str(path))
        csv_node.refresh_domains({})
        csv_node.params.set("c1", "r")
        csv_node.params.set("c2", "t")
        csv_node.params.set("c3", "p")
        csv_node.params.set("values", {"val"})
        csv_node.params.set("table_format", "basic")
        engine = csv_node.evaluate({})
        assert engine.table_format == "basic"


# ---------------------------------------------------------------------------
# Real data (marker: realdata) -- a user-supplied fixed-width time
# series with ISO timestamps.
# ---------------------------------------------------------------------------

_TIME_SERIES_DAT = Path(os.environ.get("PVA_TIME_SERIES_DAT", "time_series_data.dat"))


@pytest.mark.realdata
class TestRealTimeSeriesTable:
    def test_fixed_width_iso_time_series(self):
        if not _TIME_SERIES_DAT.exists():
            pytest.skip(f"real time-series sample file not found: {_TIME_SERIES_DAT}")
        engine = TableEngine(
            _TIME_SERIES_DAT,
            format="dat",
            table_format="fixed_width",
            coords=("pos_r", "pos_t", "pos_p"),
            values=("spacecraft_br", "simulation_br"),
            time="time",
        )
        out = engine.call("readall")
        assert out.r.shape == (648,)
        assert np.all(np.diff(out.time.value) > 0)
        assert out.time.value[0] == pytest.approx(
            Time("2024-04-09T06:00:00").mjd, abs=1e-9
        )

    def test_auto_table_format_also_reads_it(self):
        # The file's lines start with '|': table_format='auto' (the
        # DAT node's own default) now peeks that and reads it as
        # fixed width too, matching the explicit-format result above.
        if not _TIME_SERIES_DAT.exists():
            pytest.skip(f"real time-series sample file not found: {_TIME_SERIES_DAT}")
        engine = TableEngine(
            _TIME_SERIES_DAT,
            format="dat",
            table_format="auto",
            coords=("pos_r", "pos_t", "pos_p"),
            values=("spacecraft_br", "simulation_br"),
            time="time",
        )
        out = engine.call("readall")
        assert out.r.shape == (648,)
        assert np.all(np.diff(out.time.value) > 0)
        assert out.time.value[0] == pytest.approx(
            Time("2024-04-09T06:00:00").mjd, abs=1e-9
        )
