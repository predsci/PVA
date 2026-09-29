"""Tests for the vendored cohoweb layer, SpacecraftEngine, SpacecraftNode,
and SpacecraftReadNode (the merged Spacecraft generator +
Spacecraft Read).

No network is touched: the vendor tests monkeypatch the module-level
Horizons / HAPI callables in ``_pva.vendor.cohoweb`` with deterministic
fakes, and the engine/node tests monkeypatch the fetch functions in
``_pva.base.engines.spacecraft`` (the ``FakeTracerMP`` seam pattern).
An opt-in live test at the bottom runs only with
``PVA_NETWORK_TESTS=1``.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.table import QTable
from astropy.time import Time

from _pva.base import (
    EngineError,
    EvaluationError,
    Graph,
    NODE_REGISTRY,
    StackDataset,
    TopologyError,
)
from _pva.base.engines.spacecraft import SpacecraftEngine
from _pva.base.nodes.generators import SpacecraftNode
from _pva.base.nodes.leaves import PlotNode
from _pva.base.nodes.materializers import SpacecraftReadNode
from _pva.base.nodes.primitives import DateTimeNode
from _pva.base.engines import spacecraft as spacecraft_mod
from _pva.base.nodes.abc import Kind, kind_of
from _pva.base.session import load_session, save_session
from _pva.base.timeaxis import SampleSpec
from _pva.vendor import cohoweb as cohoweb_mod
from _pva.vendor.cohoweb import (
    CohowebError,
    PHYS_UNITS,
    QUANTITY_CHOICES,
    SCKEYS,
    fetch_clean_spacecraft_data,
    fetch_clean_spacecraft_ephemeris,
    fetch_spacecraft_meta_data,
)

N_HOURS = 6  # fake ephemeris length


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


def _ephem_qtable(n: int = N_HOURS) -> QTable:
    """A deterministic clean-fetch table (time + pos_r/t/p)."""
    table = QTable()
    table["time"] = Time("2024-01-01T00:00:00", scale="utc") + (np.arange(n) * u.hour)
    table["pos_r"] = np.linspace(10.0, 20.0, n) * u.R_sun
    table["pos_t"] = np.linspace(1.0, 1.5, n) * u.rad
    table["pos_p"] = np.linspace(0.0, 3.0, n) * u.rad
    return table


class FakeFetch:
    """Records engine-level fetch calls; returns synthetic tables."""

    calls: list[tuple] = []
    fail_next = False

    @classmethod
    def reset(cls) -> None:
        cls.calls = []
        cls.fail_next = False

    @classmethod
    def _maybe_fail(cls) -> None:
        if cls.fail_next:
            cls.fail_next = False
            raise RuntimeError("archive says no")

    @classmethod
    def ephemeris(cls, sc, t0=None, t1=None):
        cls._maybe_fail()
        cls.calls.append(("ephemeris", sc, t0, t1))
        return _ephem_qtable()

    @classmethod
    def data(cls, sc, t0=None, t1=None, quantities=None):
        cls._maybe_fail()
        cls.calls.append(("data", sc, t0, t1, frozenset(quantities or ())))
        table = _ephem_qtable()
        for i, q in enumerate(sorted(quantities or QUANTITY_CHOICES)):
            table[q] = (np.arange(N_HOURS, dtype=float) + 10.0 * i) * (PHYS_UNITS[q])
        return table


@pytest.fixture()
def fake(monkeypatch, tmp_path: Path):
    """Install the fetch fakes and point the default cache at tmp
    (tests must never write the real user cache)."""
    FakeFetch.reset()
    monkeypatch.setattr(
        spacecraft_mod, "fetch_clean_spacecraft_ephemeris", FakeFetch.ephemeris
    )
    monkeypatch.setattr(spacecraft_mod, "fetch_clean_spacecraft_data", FakeFetch.data)
    monkeypatch.setattr(spacecraft_mod, "default_cache_dir", lambda: tmp_path / "cache")
    return FakeFetch


# -- vendor-layer fakes ------------------------------------------------------


class FakeHorizons:
    """Stands in for ``get_position_from_horizons`` in the vendor
    module: hourly tables for range queries, exact times otherwise."""

    calls: list[tuple] = []
    times_result: QTable | None = None  # override for the sync-mismatch test

    @classmethod
    def reset(cls) -> None:
        cls.calls = []
        cls.times_result = None

    @classmethod
    def fetch(cls, body, time="now", **kwargs):
        cls.calls.append((body, time))
        if isinstance(time, dict):
            start = Time(time["start"], scale="utc")
            stop = Time(time["stop"], scale="utc")
            n = int(round((stop - start).to_value(u.hour))) + 1
            times = start + np.arange(n) * u.hour
        else:
            if cls.times_result is not None:
                return cls.times_result
            times = Time(np.atleast_1d(np.asarray(time, dtype="datetime64[s]")))
        table = QTable()
        table["time"] = times
        index = np.arange(len(times), dtype=float)
        table["r"] = (10.0 + index) * u.R_sun
        table["t"] = np.full(len(times), 1.2) * u.rad
        table["p"] = np.full(len(times), 0.4) * u.rad
        return table


_HAPI_PARAMETERS = [
    {"name": "Time", "units": None, "fill": None},
    {"name": "BR", "units": "nT", "fill": "-1.0E31"},
    {"name": "BN", "units": "nT", "fill": "-1.0E31"},
    {"name": "BT", "units": "nT", "fill": "-1.0E31"},
    {"name": "V", "units": "km/s", "fill": "-1.0E31"},
    {"name": "elevAngle", "units": "Deg", "fill": "-1.0E31"},
    {"name": "azimuthAngle", "units": "Deg", "fill": "-1.0E31"},
    {"name": "protonDensity", "units": "N/cm3", "fill": "-1.0E31"},
    {"name": "protonTemp", "units": "Deg K", "fill": "-1.0E31"},
]

_HAPI_N = 4  # rows the fake data fetch returns


class FakeHapi:
    """Stands in for ``hapiclient.hapi``: metadata without a time
    range, a deterministic hourly recarray with one."""

    calls: list[tuple] = []

    @classmethod
    def reset(cls) -> None:
        cls.calls = []

    @classmethod
    def fetch(cls, server, dataset, *args, **kwargs):
        cls.calls.append((server, dataset, args))
        if not args:
            return {
                "parameters": _HAPI_PARAMETERS,
                "startDate": "2020-01-01T00:00:00Z",
                "stopDate": "2026-01-01T00:00:00Z",
            }
        dtype = [("Time", "S24")] + [(p["name"], "f8") for p in _HAPI_PARAMETERS[1:]]
        data = np.zeros(_HAPI_N, dtype=dtype)
        hours = np.arange(_HAPI_N)
        data["Time"] = np.array([f"2024-01-02T{h:02d}:00:00Z".encode() for h in hours])
        data["BR"] = 1.0 + hours  # nT
        data["BN"] = 2.0 + hours
        data["BT"] = 3.0 + hours
        data["V"] = 400.0 + hours  # km/s
        data["elevAngle"] = 0.0  # Deg -> vr == V
        data["azimuthAngle"] = 0.0
        data["protonDensity"] = 5.0 + hours  # N/cm3
        data["protonTemp"] = 2.0e6  # Deg K
        return (data,)


@pytest.fixture()
def fake_archives(monkeypatch):
    FakeHorizons.reset()
    FakeHapi.reset()
    monkeypatch.setattr(cohoweb_mod, "get_position_from_horizons", FakeHorizons.fetch)
    monkeypatch.setattr(cohoweb_mod, "hapi", FakeHapi.fetch)
    return FakeHorizons, FakeHapi


# ---------------------------------------------------------------------------
# Vendor layer
# ---------------------------------------------------------------------------


class TestClampWindow:
    LO = datetime(2020, 1, 1)
    HI = datetime(2025, 1, 1)

    def test_parses_iso_strings(self):
        out = cohoweb_mod._clamp_window(
            "2021-06-01T00:00:00", "2022-06-01T00:00:00", self.LO, self.HI
        )
        assert out == {
            "t0": datetime(2021, 6, 1),
            "t1": datetime(2022, 6, 1),
        }

    def test_blank_bounds_default_to_the_window(self):
        out = cohoweb_mod._clamp_window(None, None, self.LO, self.HI)
        assert out == {"t0": self.LO, "t1": self.HI}

    def test_out_of_window_clamps_with_warning(self):
        with pytest.warns(UserWarning, match="availability window"):
            out = cohoweb_mod._clamp_window(
                "2010-01-01T00:00:00", None, self.LO, self.HI
            )
        assert out["t0"] == self.LO

    def test_reversed_range_swaps(self):
        with pytest.warns(UserWarning, match="swapping"):
            out = cohoweb_mod._clamp_window(
                "2023-01-01T00:00:00",
                "2021-01-01T00:00:00",
                self.LO,
                self.HI,
            )
        assert out["t0"] < out["t1"]

    def test_unknown_window_requires_explicit_times(self):
        with pytest.raises(CohowebError, match="provide"):
            cohoweb_mod._clamp_window(None, None, None, None)
        out = cohoweb_mod._clamp_window(
            "2021-01-01T00:00:00", "2021-02-01T00:00:00", None, None
        )
        assert out["t0"] == datetime(2021, 1, 1)


class TestHourChunks:
    """The last chunk's ``hi`` lands exactly on ``trange_hours`` —
    no more +1 overshoot past the requested window end."""

    def test_single_chunk_ends_exactly_at_trange(self):
        chunks = list(cohoweb_mod._hour_chunks(np.timedelta64(48, "h")))
        assert len(chunks) == 1
        lo, hi = chunks[0]
        assert lo == np.timedelta64(0, "h")
        assert hi == np.timedelta64(48, "h")

    def test_multi_chunk_last_ends_exactly_at_trange(self, monkeypatch):
        monkeypatch.setattr(cohoweb_mod, "JPL_CHUNK_SIZE", 48)
        chunks = list(cohoweb_mod._hour_chunks(np.timedelta64(120, "h")))
        assert [lo for lo, _ in chunks] == [np.timedelta64(h, "h") for h in (0, 48, 96)]
        assert chunks[-1][1] == np.timedelta64(120, "h")

    def test_degenerate_window(self):
        chunks = list(cohoweb_mod._hour_chunks(np.timedelta64(0, "h")))
        assert chunks == [(np.timedelta64(0, "h"), np.timedelta64(0, "h"))]


class TestEphemerisFetch:
    def test_hourly_window(self, fake_archives):
        horizons, _ = fake_archives
        table = fetch_clean_spacecraft_ephemeris(
            "psp", "2024-01-01T00:00:00", "2024-01-03T00:00:00"
        )
        assert table.colnames == ["time", "pos_r", "pos_t", "pos_p"]
        # 48 hours inclusive: the chunk end lands exactly on t1.
        assert len(table) == 49
        ((body, query),) = horizons.calls
        assert body == SCKEYS["psp"].jpl
        assert query["step"] == "1h"

    def test_clamps_to_the_sckeys_window(self, fake_archives):
        horizons, _ = fake_archives
        with pytest.warns(UserWarning, match="availability window"):
            fetch_clean_spacecraft_ephemeris(
                "psp", "2000-01-01T00:00:00", "2018-08-20T00:00:00"
            )
        ((_, query),) = horizons.calls
        # Start clamped to PSP's jplt0, ceiled to the hour.
        assert Time(query["start"]).datetime >= SCKEYS["psp"].jplt0

    def test_chunks_long_windows(self, fake_archives, monkeypatch):
        horizons, _ = fake_archives
        monkeypatch.setattr(cohoweb_mod, "JPL_CHUNK_SIZE", 48)
        fetch_clean_spacecraft_ephemeris(
            "psp", "2024-01-01T00:00:00", "2024-01-06T00:00:00"
        )  # 120 hours -> chunks of 48
        assert len(horizons.calls) == 3

    def test_no_jpl_key_raises(self, fake_archives):
        with pytest.raises(CohowebError, match="jpl"):
            fetch_clean_spacecraft_ephemeris("helios1")

    def test_unknown_spacecraft_raises(self, fake_archives):
        with pytest.raises(CohowebError, match="member"):
            fetch_clean_spacecraft_ephemeris("voyager9")


class TestMetaData:
    def test_regex_matching_and_axis_relabel(self, fake_archives):
        meta = fetch_spacecraft_meta_data("psp")
        assert set(meta.meta_) == {
            "time",
            "br",
            "bt",
            "bp",
            "flow_speed",
            "flow_elev",
            "flow_azim",
            "rho",
            "t",
        }
        # The deliberate relabel: HAPI BN -> bt, HAPI BT -> bp.
        assert meta.meta_["bt"]["name"] == "BN"
        assert meta.meta_["bp"]["name"] == "BT"
        assert meta.t0 == datetime(2020, 1, 1)

    def test_no_hapi_key_raises(self, fake_archives):
        with pytest.raises(CohowebError, match="hapi"):
            fetch_spacecraft_meta_data("soho")

    def test_missing_hapiclient_raises_cohoweb_error(self, monkeypatch):
        monkeypatch.setattr(cohoweb_mod, "hapi", None)
        with pytest.raises(CohowebError, match="hapiclient"):
            fetch_spacecraft_meta_data("psp")


class TestDataFetch:
    def test_clean_table_units_and_sync(self, fake_archives):
        table = fetch_clean_spacecraft_data("psp")
        # The JPL ephemeris chunk ends exactly at the HAPI window's
        # last hour -- no padding row.
        assert len(table) == _HAPI_N
        assert set(table.colnames) == {
            "time",
            "pos_r",
            "pos_t",
            "pos_p",
            *QUANTITY_CHOICES,
        }
        # nT -> G, Deg K -> MK, N/cm3 -> cm^-3; the aliases parse.
        assert table["br"].unit == u.G
        np.testing.assert_allclose(table["br"].value[0], 1.0e-5)
        assert table["t"].unit == u.MK
        np.testing.assert_allclose(table["t"].value[0], 2.0)
        assert table["rho"].unit == u.cm**-3
        # elev = azim = 0 -> vr == flow_speed, vt == vp == 0.
        np.testing.assert_allclose(
            table["vr"].value[:_HAPI_N], table["flow_speed"].value[:_HAPI_N]
        )
        np.testing.assert_allclose(table["vt"].value[:_HAPI_N], 0.0)
        # Required test: no trailing all-NaN padding row.
        assert not np.isnan(table["br"].value).any()

    def test_fill_values_become_nan(self, fake_archives, monkeypatch):
        original = FakeHapi.fetch

        def with_fill(server, dataset, *args, **kwargs):
            out = original(server, dataset, *args, **kwargs)
            if args:
                out[0]["BR"][1] = -1.0e31
            return out

        monkeypatch.setattr(cohoweb_mod, "hapi", with_fill)
        table = fetch_clean_spacecraft_data("psp", quantities={"br"})
        assert np.isnan(table["br"].value[1])

    def test_quantity_subset(self, fake_archives):
        table = fetch_clean_spacecraft_data("psp", quantities={"rho"})
        assert "rho" in table.colnames
        assert "br" not in table.colnames

    def test_sync_mismatch_raises_cohoweb_error(self, fake_archives, monkeypatch):
        horizons, _ = fake_archives

        def short_range(body, time="now", **kwargs):
            if isinstance(time, dict):
                # Three of the four HAPI hours -> a times-fetch for the
                # missing hour, which returns garbage.
                time = dict(time, stop=Time(time["start"]) + 2 * u.hour)
                return FakeHorizons.fetch(body, time, **kwargs)
            table = QTable()
            table["time"] = Time("2000-01-01T00:00:00", scale="utc") + (
                np.arange(len(np.atleast_1d(np.asarray(time)))) * u.hour
            )
            table["r"] = np.ones(len(table["time"])) * u.R_sun
            table["t"] = np.ones(len(table["time"])) * u.rad
            table["p"] = np.ones(len(table["time"])) * u.rad
            return table

        monkeypatch.setattr(cohoweb_mod, "get_position_from_horizons", short_range)
        with pytest.raises(CohowebError, match="aligned"):
            fetch_clean_spacecraft_data("psp", quantities={"br"})


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


def _engine(
    tmp_path: Path,
    sc: str = "psp",
    *,
    spec: SampleSpec | None = None,
    quantities: tuple[str, ...] = (),
) -> SpacecraftEngine:
    return SpacecraftEngine(
        sc, spec=spec, quantities=quantities, cache_dir=tmp_path / "cache"
    )


class TestEngineLifecycle:
    def test_unknown_spacecraft_at_construction(self, tmp_path):
        with pytest.raises(EngineError, match="unknown spacecraft"):
            _engine(tmp_path, sc="sputnik")

    def test_build_is_idempotent_and_offline(self, fake, tmp_path):
        engine = _engine(tmp_path)
        engine.build()
        assert engine.built
        engine.build()
        assert fake.calls == []  # no network at build

    def test_dispose_twice_safe(self, fake, tmp_path):
        engine = _engine(tmp_path)
        engine.build()
        engine.dispose()
        engine.dispose()
        assert not engine.built

    def test_call_autobuilds(self, fake, tmp_path):
        engine = _engine(tmp_path)
        stack = engine.call("ephemeris", cache=False)
        assert engine.built
        assert isinstance(stack, StackDataset)

    def test_kind_of_engine(self, fake, tmp_path):
        assert kind_of(_engine(tmp_path)) == Kind("generator", "spacecraft")


class TestEngineCall:
    def test_unknown_routine(self, fake, tmp_path):
        with pytest.raises(EngineError, match="no routine"):
            _engine(tmp_path).call("orbit")

    def test_unknown_kwarg(self, fake, tmp_path):
        with pytest.raises(EngineError, match="unknown parameters"):
            _engine(tmp_path).call("ephemeris", warp=9)

    def test_data_needs_a_hapi_key(self, fake, tmp_path):
        with pytest.raises(EngineError, match="in-situ"):
            _engine(tmp_path, sc="soho").call("data", cache=False)

    def test_ephemeris_needs_a_jpl_id(self, fake, tmp_path):
        with pytest.raises(EngineError, match="Horizons"):
            _engine(tmp_path, sc="helios1").call("ephemeris", cache=False)

    def test_unknown_quantity(self, fake, tmp_path):
        with pytest.raises(EngineError, match="unknown quantities"):
            _engine(tmp_path).call("data", quantities=["banana"], cache=False)

    def test_ephemeris_stack(self, fake, tmp_path):
        stack = _engine(tmp_path).call(
            "ephemeris",
            t0="2024-01-01T00:00:00",
            t1="2024-01-02T00:00:00",
            cache=False,
        )
        assert isinstance(stack, StackDataset)
        assert stack.r.unit == u.R_sun
        assert list(stack.values) == []
        assert stack.time.unit == u.day  # MJD
        assert fake.calls == [
            ("ephemeris", "psp", "2024-01-01T00:00:00", "2024-01-02T00:00:00")
        ]

    def test_data_value_order_is_canonical_time_last(self, fake, tmp_path):
        stack = _engine(tmp_path).call(
            "data", quantities=["t", "br", "flow_speed"], cache=False
        )
        # Canonical order regardless of the request order; time trails
        # so the viewport colors by a measured quantity.
        assert list(stack.values) == ["br", "t", "flow_speed"]
        assert stack.time is not None

    def test_data_blank_quantities_means_all(self, fake, tmp_path):
        stack = _engine(tmp_path).call("data", cache=False)
        assert list(stack.values) == list(spacecraft_mod.CANONICAL_QUANTITIES)
        assert stack.time is not None

    def test_fetch_failure_wraps(self, fake, tmp_path):
        fake.fail_next = True
        with pytest.raises(EngineError, match="archive says no"):
            _engine(tmp_path).call("ephemeris", cache=False)

    def test_determinism(self, fake, tmp_path):
        engine = _engine(tmp_path)
        a = engine.call("ephemeris", cache=False)
        b = engine.call("ephemeris", cache=False)
        np.testing.assert_array_equal(a.r.value, b.r.value)
        np.testing.assert_array_equal(a.time.value, b.time.value)

    def test_malformed_table_shape_raises_engine_error(
        self, fake, tmp_path, monkeypatch
    ):
        # _as_stack's except widened to PvaError | UnitConversionError
        # -- a StackDataset shape-validation failure (ValidationError, a
        # PvaError) must become an EngineError here too, not escape raw.
        class _BadTime:
            mjd = np.array([1.0, 2.0])

        class _BadTable:
            colnames = ["time", "pos_r", "pos_t", "pos_p"]

            def __getitem__(self, key):
                return {
                    "time": _BadTime(),
                    "pos_r": np.array([1.0, 2.0]) * u.R_sun,
                    "pos_t": np.array([1.0]) * u.rad,  # mismatched length
                    "pos_p": np.array([1.0, 2.0]) * u.rad,
                }[key]

        monkeypatch.setattr(
            spacecraft_mod,
            "fetch_clean_spacecraft_ephemeris",
            lambda sc, t0=None, t1=None: _BadTable(),
        )
        with pytest.raises(EngineError, match="validation"):
            _engine(tmp_path).call("ephemeris", cache=False)


class TestLastWarnings:
    """SpacecraftEngine.call captures _clamp_window's warnings.warn
    messages as last_warnings, reset per call.  Uses fake_archives (the
    real cohoweb fetch/clamp path with only Horizons/HAPI faked) rather
    than the engine-level `fake` fixture, so the real clamp actually
    runs."""

    def test_populated_when_a_bound_is_clamped(self, fake_archives, tmp_path):
        engine = SpacecraftEngine("psp", cache_dir=tmp_path / "cache")
        assert engine.last_warnings == ()
        engine.call(
            "ephemeris",
            t0="2000-01-01T00:00:00",
            t1="2018-08-20T00:00:00",
            cache=False,
        )
        assert len(engine.last_warnings) == 1
        assert "availability window" in engine.last_warnings[0]

    def test_empty_when_nothing_is_clamped(self, fake_archives, tmp_path):
        engine = SpacecraftEngine("psp", cache_dir=tmp_path / "cache")
        engine.call(
            "ephemeris",
            t0="2024-01-01T00:00:00",
            t1="2024-01-02T00:00:00",
            cache=False,
        )
        assert engine.last_warnings == ()

    def test_reset_on_a_cache_hit(self, fake_archives, tmp_path):
        engine = SpacecraftEngine("psp", cache_dir=tmp_path / "cache")
        kwargs = {
            "t0": "2000-01-01T00:00:00",
            "t1": "2018-08-20T00:00:00",
            "cache": True,
        }
        engine.call("ephemeris", **kwargs)
        assert engine.last_warnings  # clamped on the real fetch
        engine.call("ephemeris", **kwargs)
        assert engine.last_warnings == ()  # served from cache: no fetch


class TestFetchCache:
    def test_cache_hit_skips_the_fetch(self, fake, tmp_path):
        engine = _engine(tmp_path)
        first = engine.call("ephemeris", t0="2024-01-01T00:00:00", cache=True)
        assert len(fake.calls) == 1
        second = engine.call("ephemeris", t0="2024-01-01T00:00:00", cache=True)
        assert len(fake.calls) == 1  # served from the cache
        np.testing.assert_array_equal(first.r.value, second.r.value)
        assert list(first.values) == list(second.values)
        assert first.r.unit == second.r.unit

    def test_cache_false_refetches(self, fake, tmp_path):
        engine = _engine(tmp_path)
        engine.call("ephemeris", cache=True)
        engine.call("ephemeris", cache=False)
        assert len(fake.calls) == 2

    def test_different_requests_miss(self, fake, tmp_path):
        engine = _engine(tmp_path)
        engine.call("ephemeris", t0="2024-01-01T00:00:00", cache=True)
        engine.call("ephemeris", t0="2024-02-01T00:00:00", cache=True)
        assert len(fake.calls) == 2

    def test_corrupt_cache_file_is_a_miss(self, fake, tmp_path):
        engine = _engine(tmp_path)
        engine.call("ephemeris", cache=True)
        (path,) = list((tmp_path / "cache").iterdir())
        path.write_bytes(b"not an npz")
        engine.call("ephemeris", cache=True)
        assert len(fake.calls) == 2  # bad file ignored, refetched

    def test_write_is_atomic_no_tmp_file_left(self, fake, tmp_path):
        # _cache_write goes through a temp file + os.replace.
        engine = _engine(tmp_path)
        engine.call("ephemeris", cache=True)
        files = sorted((tmp_path / "cache").iterdir())
        assert [f.suffix for f in files] == [".npz"]

    def test_write_failure_leaves_no_tmp_file(self, fake, tmp_path, monkeypatch):
        # Amendment item 4: the .tmp file is cleaned up (finally) if
        # np.savez raises, not left behind on a crashed write.
        engine = _engine(tmp_path)

        def boom(*a, **k):
            raise OSError("disk full")

        monkeypatch.setattr(spacecraft_mod.np, "savez", boom)
        with pytest.raises(OSError, match="disk full"):
            engine.call("ephemeris", cache=True)
        cache_dir = tmp_path / "cache"
        assert not cache_dir.is_dir() or list(cache_dir.iterdir()) == []

    def test_persistent_read_failure_logged_once(self, fake, tmp_path, monkeypatch):
        engine = _engine(tmp_path)
        engine.call("ephemeris", cache=True)
        (path,) = list((tmp_path / "cache").iterdir())
        path.write_bytes(b"not an npz")
        # Keep the file corrupt across both calls (no re-write).  A
        # __slots__ engine has no instance __dict__: patch the class.
        monkeypatch.setattr(
            SpacecraftEngine, "_cache_write", lambda self, *a, **k: None
        )
        with pytest.warns(UserWarning, match="could not be read") as record:
            engine.call("ephemeris", cache=True)
            engine.call("ephemeris", cache=True)
        assert len(record) == 1

    def test_data_cache_round_trips_values(self, fake, tmp_path):
        engine = _engine(tmp_path)
        first = engine.call("data", quantities=["br", "rho"], cache=True)
        second = engine.call("data", quantities=["br", "rho"], cache=True)
        assert len(fake.calls) == 1
        assert list(second.values) == ["br", "rho"]
        for name in first.values:
            np.testing.assert_array_equal(
                first.values[name].value, second.values[name].value
            )
            assert first.values[name].unit == second.values[name].unit
        assert first.time is not None and second.time is not None
        np.testing.assert_array_equal(first.time.value, second.time.value)

    def test_duplicate_time_stamps_deduped_with_warning(self, fake, tmp_path, monkeypatch):
        # _as_stack stable-sorts and drops an exact duplicate
        # stamp, recording it on last_warnings rather than raising (a
        # duplicate would otherwise violate the strictly-increasing
        # time-scale invariant).
        def dup_ephemeris(sc, t0=None, t1=None):
            table = _ephem_qtable()
            table["time"][1] = table["time"][0]  # duplicate the first stamp
            return table

        monkeypatch.setattr(
            spacecraft_mod, "fetch_clean_spacecraft_ephemeris", dup_ephemeris
        )
        engine = _engine(tmp_path)
        stack = engine.call("ephemeris", cache=False)
        assert stack.shape == (N_HOURS - 1,)
        assert np.all(np.diff(stack.time.value) > 0)
        assert any("duplicate" in w for w in engine.last_warnings)

    def test_cache_round_trips_the_time_scale(self, fake, tmp_path):
        engine = _engine(tmp_path)
        first = engine.call("ephemeris", cache=True)
        assert len(fake.calls) == 1
        second = engine.call("ephemeris", cache=True)
        assert len(fake.calls) == 1  # served from the cache
        assert first.time is not None and second.time is not None
        np.testing.assert_allclose(first.time.value, second.time.value)
        assert second.time.unit == u.day

    def test_pre_stage_f_cache_file_misses_via_the_v2_key(self, fake, tmp_path):
        # The cache digest carries a "v2|" token, so a cache file
        # written under the old key naming scheme simply misses --
        # never mis-loaded as if it carried today's time key.
        engine = _engine(tmp_path)
        engine.call("ephemeris", cache=True)
        assert len(fake.calls) == 1
        cache_dir = tmp_path / "cache"
        (real_path,) = list(cache_dir.iterdir())
        # Simulate a v1 cache file: same stack, written at the
        # pre-"v2|" digest for the same request.
        import hashlib

        v1_key = "|".join(("psp", "ephemeris", "None", "None", ""))
        v1_digest = hashlib.sha1(v1_key.encode()).hexdigest()
        v1_path = cache_dir / f"psp_ephemeris_{v1_digest}.npz"
        assert v1_path != real_path
        real_path.rename(v1_path)
        assert list(cache_dir.iterdir()) == [v1_path]

        fake.reset()
        engine2 = _engine(tmp_path)
        engine2.call("ephemeris", cache=True)
        assert len(fake.calls) == 1  # v1 file ignored -- refetched


# ---------------------------------------------------------------------------
# Engine: the 'read' routine (SampleSpec row selection)
# ---------------------------------------------------------------------------


class TestEngineRead:
    def test_no_component_returns_everything_canonical_order(self, fake, tmp_path):
        spec = SampleSpec(t0=None, t1=None, sampling="all")
        engine = _engine(tmp_path, spec=spec, quantities=("t", "br"))
        stack = engine.call("read", cache=False)
        assert list(stack.values) == ["br", "t"]
        assert stack.time is not None

    def test_ephemeris_component_served_from_data_when_quantities_selected(
        self, fake, tmp_path
    ):
        spec = SampleSpec(t0=None, t1=None, sampling="all")
        engine = _engine(tmp_path, spec=spec, quantities=("br",))
        stack = engine.call("read", component="ephemeris", cache=False)
        assert list(stack.values) == []
        assert stack.time is not None
        assert [c[0] for c in fake.calls] == ["data"]  # one data call, no ephemeris

    def test_ephemeris_component_served_from_ephemeris_when_no_quantities(
        self, fake, tmp_path
    ):
        spec = SampleSpec(t0=None, t1=None, sampling="all")
        engine = _engine(tmp_path, spec=spec)
        stack = engine.call("read", component="ephemeris", cache=False)
        assert list(stack.values) == []
        assert stack.time is not None
        assert [c[0] for c in fake.calls] == ["ephemeris"]

    def test_unknown_component_raises_listing_choices(self, fake, tmp_path):
        spec = SampleSpec(t0=None, t1=None, sampling="all")
        engine = _engine(tmp_path, spec=spec, quantities=("br",))
        with pytest.raises(EngineError, match="br"):
            engine.call("read", component="vt", cache=False)

    def test_linspace_snaps_with_tie_to_earlier_row(self, fake, tmp_path):
        spec = SampleSpec(t0=None, t1=None, sampling="linspace", n=3)
        engine = _engine(tmp_path, spec=spec)
        stack = engine.call("read", cache=False)
        table = _ephem_qtable()
        expected_mjd = table["time"][[0, 2, 5]].mjd
        np.testing.assert_allclose(stack.time.value, expected_mjd)
        np.testing.assert_allclose(stack.r.value, [10.0, 14.0, 20.0])

    def test_explicit_snaps_to_nearest_rows(self, fake, tmp_path):
        table = _ephem_qtable()
        times = (table["time"][1].isot, table["time"][4].isot)
        spec = SampleSpec(t0=None, t1=None, sampling="explicit", times=times)
        engine = _engine(tmp_path, spec=spec)
        stack = engine.call("read", cache=False)
        np.testing.assert_allclose(
            stack.r.value, [table["pos_r"].value[1], table["pos_r"].value[4]]
        )

    def test_explicit_far_time_dropped_with_warning(self, fake, tmp_path):
        spec = SampleSpec(
            t0=None,
            t1=None,
            sampling="explicit",
            times=("2024-01-01T02:00:00", "2024-01-01T20:00:00"),
        )
        engine = _engine(tmp_path, spec=spec)
        stack = engine.call("read", cache=False)
        assert stack.shape == (1,)
        assert len(engine.last_warnings) == 1
        assert "dropped" in engine.last_warnings[0]

    def test_geomspace_collapses_with_warning(self, fake, tmp_path):
        spec = SampleSpec(t0=None, t1=None, sampling="geomspace", n=6)
        engine = _engine(tmp_path, spec=spec)
        stack = engine.call("read", cache=False)
        assert stack.shape[0] < 6
        assert any("collapsed" in w for w in engine.last_warnings)

    def test_window_mode_is_inclusive(self, fake, tmp_path):
        spec = SampleSpec(t0=None, t1=None, sampling="all")
        engine = _engine(tmp_path, spec=spec)
        stack = engine.call(
            "read",
            time_mode="window",
            t_start="2024-01-01T01:00:00",
            t_end="2024-01-01T03:00:00",
            cache=False,
        )
        assert stack.shape == (3,)

    def test_instant_mode_returns_one_point(self, fake, tmp_path):
        spec = SampleSpec(t0=None, t1=None, sampling="all")
        engine = _engine(tmp_path, spec=spec)
        stack = engine.call(
            "read", time_mode="instant", time="2024-01-01T02:00:00", cache=False
        )
        assert stack.shape == (1,)

    def test_instant_mode_miss_raises(self, fake, tmp_path):
        spec = SampleSpec(t0=None, t1=None, sampling="all")
        engine = _engine(tmp_path, spec=spec)
        with pytest.raises(EngineError, match="1h"):
            engine.call(
                "read", time_mode="instant", time="2024-01-03T12:00:00", cache=False
            )

    def test_memo_two_reads_cache_false_fetch_once(self, fake, tmp_path):
        spec = SampleSpec(t0=None, t1=None, sampling="all")
        engine = _engine(tmp_path, spec=spec)
        engine.call("read", component="ephemeris", cache=False)
        engine.call("read", component="ephemeris", cache=False)
        assert len(fake.calls) == 1

    def test_dispose_clears_the_memo(self, fake, tmp_path):
        spec = SampleSpec(t0=None, t1=None, sampling="all")
        engine = _engine(tmp_path, spec=spec)
        engine.call("read", cache=False)
        engine.dispose()
        engine.call("read", cache=False)
        assert len(fake.calls) == 2

    def test_hapi_only_body_serves_ephemeris_via_data(self, fake, tmp_path):
        spec = SampleSpec(t0=None, t1=None, sampling="all")
        engine = _engine(tmp_path, sc="helios1", spec=spec)
        stack = engine.call("read", cache=False)
        assert list(stack.values) == []
        assert stack.time is not None
        assert [c[0] for c in fake.calls] == ["data"]

    def test_soho_with_quantities_raises_at_construction(self, tmp_path):
        with pytest.raises(EngineError, match="in-situ"):
            _engine(tmp_path, sc="soho", quantities=("br",))

    def test_read_without_a_spec_raises(self, fake, tmp_path):
        engine = _engine(tmp_path)  # no spec
        with pytest.raises(EngineError, match="SampleSpec"):
            engine.call("read", cache=False)

    def test_all_rows_dropped_raises_in_every_time_mode(self, fake, tmp_path):
        # Every requested time snapping past
        # the 1h tolerance must raise -- not return a silent zero-row
        # stack ('all') or crash with an IndexError on an empty
        # sampled_axis ('window'/'instant').
        spec = SampleSpec(
            t0=None, t1=None, sampling="explicit", times=("2024-01-05T00:00:00",)
        )
        for mode, kwargs in (
            ("all", {}),
            ("window", {"t_start": "2024-01-01T00:00:00"}),
            ("instant", {"time": "2024-01-01T02:00:00"}),
        ):
            engine = _engine(tmp_path, spec=spec)
            with pytest.raises(EngineError, match="nothing left to read"):
                engine.call("read", time_mode=mode, cache=False, **kwargs)


class TestEngineSummary:
    def test_none_before_build(self, tmp_path):
        assert _engine(tmp_path).summary() is None

    def test_components_caption_kind(self, fake, tmp_path):
        spec = SampleSpec(t0=None, t1=None, sampling="all")
        engine = _engine(tmp_path, spec=spec, quantities=("br", "t"))
        engine.build()
        summary = engine.summary()
        assert summary.kind == "spacecraft"
        assert [c.name for c in summary.components] == ["ephemeris", "br", "t"]
        assert "psp" in summary.caption
        assert "2" in summary.caption


class TestEngineWindow:
    def test_psp_falls_back_to_sckeys_window(self, tmp_path):
        engine = _engine(tmp_path)
        keys = SCKEYS["psp"]
        assert engine.window() == (
            keys.jplt0.strftime("%Y-%m-%dT%H:%M:%S"),
            keys.jplt1.strftime("%Y-%m-%dT%H:%M:%S"),
        )

    def test_earth_has_no_window(self, tmp_path):
        assert _engine(tmp_path, sc="earth").window() == (None, None)

    def test_spec_window_wins_when_resolved(self, tmp_path):
        spec = SampleSpec(
            t0="2024-01-01T00:00:00", t1="2024-01-02T00:00:00", sampling="all"
        )
        engine = _engine(tmp_path, spec=spec)
        assert engine.window() == ("2024-01-01T00:00:00", "2024-01-02T00:00:00")


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------


class TestSpacecraftNode:
    def test_registered(self):
        assert "Spacecraft" in NODE_REGISTRY
        assert NODE_REGISTRY.get("Spacecraft").family == "generators"
        # The ACTION-era result-node type is gone.
        assert "Spacecraft Data" not in NODE_REGISTRY

    def test_no_ports_root_generator(self):
        assert SpacecraftNode().inputs == {}

    def test_declared_param_order(self):
        assert [p.name for p in SpacecraftNode().params] == [
            "spacecraft",
            "sampling",
            "t0",
            "t1",
            "n",
            "times",
            "quantities",
        ]

    def test_visible_params_all_sampling_hides_n_and_times(self):
        node = SpacecraftNode()
        assert node.visible_params() == (
            "spacecraft",
            "sampling",
            "t0",
            "t1",
            "quantities",
        )

    def test_visible_params_linspace_shows_n_not_times(self):
        node = SpacecraftNode()
        node.params.set("sampling", "linspace")
        names = node.visible_params()
        assert "n" in names
        assert "times" not in names
        assert "t0" in names and "t1" in names

    def test_visible_params_explicit_shows_times_not_t0_t1(self):
        node = SpacecraftNode()
        node.params.set("sampling", "explicit")
        names = node.visible_params()
        assert "times" in names
        assert "t0" not in names and "t1" not in names and "n" not in names

    def test_visible_params_hides_quantities_for_a_planet(self):
        node = SpacecraftNode()
        node.params.set("spacecraft", "earth")
        assert "quantities" not in node.visible_params()

    def test_evaluate_returns_engine_handle(self, fake):
        node = SpacecraftNode()
        engine = node.evaluate({})
        assert isinstance(engine, SpacecraftEngine)
        assert engine.sc == "psp"
        assert engine.spec == SampleSpec(t0=None, t1=None, sampling="all")
        assert kind_of(engine) == node.output_kind()

    def test_blank_choice_raises(self, fake):
        node = SpacecraftNode()
        node.params["spacecraft"].set(None)
        with pytest.raises(EvaluationError, match="choose a spacecraft"):
            node.evaluate({})

    def test_explicit_empty_times_raises(self, fake):
        node = SpacecraftNode()
        node.params.set("sampling", "explicit")
        with pytest.raises(EvaluationError):
            node.evaluate({})

    def test_identity_rebuild_on_choice_change(self, fake):
        node = SpacecraftNode()
        node.evaluate({})
        first = node.engine
        node.params.set("spacecraft", "solo")
        node.evaluate({})
        second = node.engine
        assert second is not first
        assert second.sc == "solo"

    def test_identity_rebuild_on_any_param_edit(self, fake):
        # Every declared param is identity-defining (class docstring):
        # even a non-CHOICE edit (sampling) schedules a new engine/spec.
        node = SpacecraftNode()
        node.evaluate({})
        first = node.engine
        node.params.set("sampling", "linspace")
        node.params.set("n", 5)
        node.evaluate({})
        second = node.engine
        assert second is not first
        assert second.spec.sampling == "linspace"
        assert second.spec.n == 5

    def test_same_choice_keeps_the_engine(self, fake):
        node = SpacecraftNode()
        node.evaluate({})
        first = node.engine
        node.evaluate({})
        assert node.engine is first

    def test_choice_edit_fires_on_changed(self, fake):
        node = SpacecraftNode()
        seen = []
        node.on_changed = lambda n, p: seen.append(p.name)
        node.params.set("spacecraft", "solo")
        assert seen == ["spacecraft"]  # node params dirty the graph

    def test_derived_window_on_choice_change(self, fake):
        node = SpacecraftNode()
        node.refresh_domains({})
        keys = SCKEYS["psp"]
        assert node.params["t0"].effective == keys.jplt0.strftime("%Y-%m-%dT%H:%M:%S")
        node.params.set("spacecraft", "earth")
        assert node.params["t0"].derived is None
        assert node.params["t1"].derived is None

    def test_no_quantities_engine_gets_empty_tuple_off_a_planet(self, fake):
        node = SpacecraftNode()
        node.params.set("spacecraft", "earth")
        engine = node.evaluate({})
        assert engine.quantities == ()


# ---------------------------------------------------------------------------
# Spacecraft Read materializer
# ---------------------------------------------------------------------------


def _sc_engine(**kwargs) -> SpacecraftEngine:
    node = SpacecraftNode()
    for name, value in kwargs.items():
        node.params.set(name, value)
    return node.evaluate({})


class TestSpacecraftReadNode:
    def test_registered(self):
        spec = NODE_REGISTRY.get("Spacecraft Read")
        assert spec.cls is SpacecraftReadNode
        assert spec.family == "materializers"
        assert "Fetch Ephemeris" not in NODE_REGISTRY
        assert "Fetch In Situ Data" not in NODE_REGISTRY

    def test_port_accepts_spacecraft_refuses_tracer(self):
        node = SpacecraftReadNode()
        assert node.inputs["sc"].accepts(Kind("generator", "spacecraft"))
        assert not node.inputs["sc"].accepts(Kind("generator", "tracer"))

    def test_exactly_three_drive_ports_no_target_or_component_param(self):
        node = SpacecraftReadNode()
        assert set(node.inputs) == {"sc"}
        drives = {name for name, port in node.port_catalog().items() if port.drives}
        assert drives == {"time", "t_start", "t_end"}
        declared = {p.name for p in node.params.declared}
        assert "target" not in declared
        assert "component" not in declared

    def test_declared_params_and_output_kind(self):
        node = SpacecraftReadNode()
        assert [p.name for p in node.params] == [
            "time_mode",
            "time",
            "t_start",
            "t_end",
            "cache",
        ]
        assert node.output_kind() == Kind("dataset", "stack")

    def test_visible_params_per_mode(self):
        node = SpacecraftReadNode()
        assert node.visible_params() == ("time_mode", "cache")
        node.params.set("time_mode", "instant")
        assert node.visible_params() == ("time_mode", "time", "cache")
        node.params.set("time_mode", "window")
        assert node.visible_params() == ("time_mode", "t_start", "t_end", "cache")

    def test_default_all_mode_reads_everything(self, fake):
        engine = _sc_engine()
        node = SpacecraftReadNode()
        node.params.set("cache", False)
        payload = node.evaluate({"sc": engine})
        assert isinstance(payload, StackDataset)
        assert list(payload.values) == []
        assert payload.time is not None

    def test_evaluate_strips_inactive_time_mode_kwargs(self, fake, monkeypatch):
        engine = _sc_engine()
        node = SpacecraftReadNode()
        node.params.set("cache", False)
        node.params.set("time", "2024-01-01T02:00:00")
        node.params.set("t_start", "2024-01-01T01:00:00")
        node.params.set("t_end", "2024-01-01T03:00:00")
        # time_mode stays 'all': the drive-port-eligible time/t_start/
        # t_end values above must never reach the engine call.  Patched
        # on the class (SpacecraftEngine is a __slots__ instance, so an
        # instance-level monkeypatch is refused).
        seen: dict = {}
        original = SpacecraftEngine.call

        def spy(self, routine, **kwargs):
            seen.update(kwargs)
            return original(self, routine, **kwargs)

        monkeypatch.setattr(SpacecraftEngine, "call", spy)
        node.evaluate({"sc": engine})
        assert seen["time_mode"] == "all"
        assert "time" not in seen
        assert "t_start" not in seen
        assert "t_end" not in seen

    def test_port_component_forwarded_to_the_engine(self, fake, monkeypatch):
        engine = _sc_engine(quantities=["br"])
        node = SpacecraftReadNode()
        node.params.set("cache", False)
        node.inputs["sc"].component = "br"
        seen: dict = {}
        original = SpacecraftEngine.call

        def spy(self, routine, **kwargs):
            seen.update(kwargs)
            return original(self, routine, **kwargs)

        monkeypatch.setattr(SpacecraftEngine, "call", spy)
        payload = node.evaluate({"sc": engine})
        assert seen["component"] == "br"
        assert list(payload.values) == ["br"]
        assert payload.time is not None

    def test_missing_engine_raises_naming_spacecraft_engine(self):
        node = SpacecraftReadNode()
        with pytest.raises(EvaluationError, match="SpacecraftEngine"):
            node.evaluate({})

    def test_last_warnings_mirrored_and_reset_on_failure(self, fake_archives, tmp_path, monkeypatch):
        monkeypatch.setattr(
            spacecraft_mod, "default_cache_dir", lambda: tmp_path / "cache"
        )
        spec = SampleSpec(
            t0="2000-01-01T00:00:00", t1="2018-08-20T00:00:00", sampling="all"
        )
        engine = SpacecraftEngine("psp", spec=spec)
        node = SpacecraftReadNode()
        node.params.set("cache", False)
        assert node.last_warnings == ()
        node.evaluate({"sc": engine})
        assert len(node.last_warnings) >= 1
        assert any("availability window" in w for w in node.last_warnings)

        # A subsequent FAILING evaluate must not leave the prior
        # (successful, warning-producing) call's warnings behind
        # (materializers.py: `self.last_warnings = ()` at the top of
        # `evaluate`, unconditionally -- before the engine call that
        # then raises).
        node.params.set("time_mode", "instant")
        node.params.set("time", "1999-01-01T00:00:00")  # far outside psp's window
        with pytest.raises(EvaluationError):
            node.evaluate({"sc": engine})
        assert node.last_warnings == ()

    def test_refresh_domains_derives_bounds_psp_vs_earth(self, fake):
        psp_engine = _sc_engine()
        node = SpacecraftReadNode()
        node.refresh_domains({"sc": psp_engine})
        keys = SCKEYS["psp"]
        assert node.params["time"].derived == keys.jplt0.strftime("%Y-%m-%dT%H:%M:%S")
        assert node.params["t_start"].derived == keys.jplt0.strftime(
            "%Y-%m-%dT%H:%M:%S"
        )
        assert node.params["t_end"].derived == keys.jplt1.strftime("%Y-%m-%dT%H:%M:%S")

        earth_engine = _sc_engine(spacecraft="earth")
        node2 = SpacecraftReadNode()
        node2.refresh_domains({"sc": earth_engine})
        assert node2.params["time"].derived is None
        assert node2.params["t_start"].derived is None
        assert node2.params["t_end"].derived is None

    def test_on_disconnect_clears_derived(self, fake):
        engine = _sc_engine()
        node = SpacecraftReadNode()
        node.refresh_domains({"sc": engine})
        assert node.params["time"].derived is not None
        node.on_input_kinds("sc", None)
        assert node.params["time"].derived is None
        assert node.params["t_start"].derived is None
        assert node.params["t_end"].derived is None

    def test_instant_mode_one_point_drives_camera_pos(self, fake):
        from _pva.base.nodes.leaves import CameraNode

        graph = Graph()
        sc = SpacecraftNode()
        graph.add_node(sc)
        read = SpacecraftReadNode()
        read.params.set("time_mode", "instant")
        read.params.set("time", "2024-01-01T02:00:00")
        read.params.set("cache", False)
        graph.add_node(read)
        graph.connect(sc.id, read.id, "sc")
        camera = CameraNode()
        graph.add_node(camera)
        graph.expose_port(camera.id, "pos")  # catalog-eligible
        graph.connect(read.id, camera.id, "pos")

        result = graph.evaluate([camera.id])
        assert not result.failed and not result.skipped
        spec = result.root_payloads[camera.id]
        assert spec.position is not None

    def test_datetime_controller_drives_instant_time_end_to_end(self, fake):
        # A DateTime controller (a manual-entry TimeStamp) wired into
        # the 'time' drive port, evaluated through a real Graph pass --
        # not the node's own params.set -- lands on the expected row.
        graph = Graph()
        sc = SpacecraftNode()
        graph.add_node(sc)
        dt = DateTimeNode()
        dt.params.set("value", "2024-01-01T02:00:00")
        graph.add_node(dt)
        read = SpacecraftReadNode()
        read.params.set("time_mode", "instant")
        read.params.set("cache", False)
        graph.add_node(read)
        graph.connect(sc.id, read.id, "sc")
        graph.expose_port(read.id, "time")  # catalog-eligible
        graph.connect(dt.id, read.id, "time")

        result = graph.evaluate([read.id])
        assert not result.failed and not result.skipped
        stack = result.root_payloads[read.id]
        assert stack.shape == (1,)
        table = _ephem_qtable()
        np.testing.assert_allclose(stack.time.value, table["time"][2].mjd)


class TestSpacecraftReadPortOccupancy:
    """The generator-only-port rule (SCHEMA § "directory
    sets"): a second edge into ``sc`` -- with or without a component --
    is refused; the port takes one handle regardless of quantity."""

    def test_second_edge_with_component_refused(self, fake):
        graph = Graph()
        sc = SpacecraftNode()
        graph.add_node(sc)
        read = SpacecraftReadNode()
        graph.add_node(read)
        graph.connect(sc.id, read.id, "sc")
        with pytest.raises(TopologyError, match="regardless of quantity"):
            graph.connect(sc.id, read.id, "sc", component="br")

    def test_second_edge_without_component_refused(self, fake):
        graph = Graph()
        sc = SpacecraftNode()
        graph.add_node(sc)
        read = SpacecraftReadNode()
        graph.add_node(read)
        graph.connect(sc.id, read.id, "sc", component="ephemeris")
        with pytest.raises(TopologyError, match="regardless of quantity"):
            graph.connect(sc.id, read.id, "sc")


# ---------------------------------------------------------------------------
# Session round trip
# ---------------------------------------------------------------------------


class TestSessionRoundTrip:
    def test_round_trip_reruns_the_read(self, fake, tmp_path):
        graph = Graph()
        node = SpacecraftNode()
        graph.add_node(node)
        read = SpacecraftReadNode()
        read.params.set("cache", False)
        graph.add_node(read)
        graph.connect(node.id, read.id, "sc")
        plot = PlotNode()
        graph.add_node(plot)
        graph.connect(read.id, plot.id, "in")

        first = graph.evaluate([plot.id])
        assert not first.failed and not first.skipped
        orig_spec = first.root_payloads[plot.id]
        assert orig_spec.call == "add_splines"  # a trajectory track

        target = save_session(graph, tmp_path / "spacecraft")
        loaded = load_session(target)
        copy = loaded.node(read.id)
        assert isinstance(copy, SpacecraftReadNode)
        assert copy.params["cache"].value is False
        assert loaded.node(node.id).params["spacecraft"].value == "psp"
        edges = loaded.producers(read.id)
        assert [(e.src, e.port) for e in edges] == [(node.id, "sc")]

        second = loaded.evaluate([plot.id])
        assert not second.failed and not second.skipped
        spec2 = second.root_payloads[plot.id]
        assert spec2.call == "add_splines"
        np.testing.assert_array_equal(spec2.data.r.value, orig_spec.data.r.value)

    def test_stale_fetch_ephemeris_type_is_refused(self, fake, tmp_path):
        # The removed node type must be refused on load -- a stale
        # session naming it is not silently migrated (no session
        # migrations).
        graph = Graph()
        node = SpacecraftNode()
        graph.add_node(node)
        read = SpacecraftReadNode()
        graph.add_node(read)
        graph.connect(node.id, read.id, "sc")
        target = save_session(graph, tmp_path / "stale")
        text = target.read_text().replace("type: Spacecraft Read", "type: Fetch Ephemeris")
        target.write_text(text)
        from _pva.base.errors import SessionError

        with pytest.raises(SessionError, match="Fetch Ephemeris"):
            load_session(target)


# ---------------------------------------------------------------------------
# Opt-in live network test
# ---------------------------------------------------------------------------


@pytest.mark.network
class TestLiveNetwork:
    def test_psp_ephemeris_short_window(self, network_enabled, tmp_path):
        engine = SpacecraftEngine("psp", cache_dir=tmp_path)
        stack = engine.call(
            "ephemeris",
            t0="2024-01-01T00:00:00",
            t1="2024-01-02T00:00:00",
            cache=False,
        )
        assert isinstance(stack, StackDataset)
        assert stack.r.unit == u.R_sun
        assert 20 <= stack.r.size <= 30  # ~25 hourly points
        assert list(stack.values) == ["time"]
        assert float(stack.r.value.min()) > 1.0

    def test_psp_read_linspace_n5_returns_five_points(self, network_enabled, tmp_path):
        spec = SampleSpec(
            t0="2024-01-01T00:00:00", t1="2024-01-02T00:00:00", sampling="linspace", n=5
        )
        engine = SpacecraftEngine("psp", spec=spec, cache_dir=tmp_path)
        stack = engine.call("read", cache=False)
        assert stack.shape == (5,)
