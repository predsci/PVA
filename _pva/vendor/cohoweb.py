"""Spacecraft-archive fetch layer, vendored from psipytools (adapted).

Provenance
----------
Adapted from Predictive Science Inc.'s `psipytools` (Apache-2.0), at commit ``a0f3411``:

- ``psipytools/data/cohoweb.py`` -- the SCKEYS registry, quantity
  regex tables, and the COHOweb/HAPI + JPL Horizons fetch functions.
- ``psipytools/data/ephemeris.py`` -- ``get_position_from_horizons``,
  trimmed to the one path this app uses (Carrington frame,
  ``observer='self'``, rtp representation).
- ``psipytools/mas/norm.py`` -- only the physical target units of
  ``to_phys`` survive, inlined as :data:`PHYS_UNITS` (the MAS
  normalization machinery itself is not needed to convert archive
  data to physical units).

Adaptations (deliberate departures from upstream)
-------------------------------------------------
This file is reformatted wholesale relative to upstream (quote style,
line wrapping, ``MappingProxyType``/``frozenset`` literals, ``Literal``
removed) -- a plain ``diff`` against ``a0f3411`` is therefore not a
useful review tool; this list is the review record instead.

- The astropy unit aliases are registered by an explicit, idempotent
  :func:`enable_coho_units` instead of at import (no global registry
  mutation as an import side effect).
- The ``$PSI_HOME/.cohoweb/pkl`` pickle cache and its ``cache_read`` /
  ``cache_write`` kwargs are gone -- the Spacecraft engine owns fetch
  caching (`base/engines/spacecraft.py`).  hapiclient's own transport
  cache (``usecache=True``) is retained.
- The time-axis alignment ``assert`` in the HAPI<->ephemeris sync, and
  the two bare ``KeyError`` raises at the spacecraft-key/API-key guards
  in :func:`fetch_spacecraft_meta_data` / :func:`fetch_clean_spacecraft
  _ephemeris`, are all :class:`CohowebError` (wrapped in ``EngineError``
  at the engine boundary; this module imports nothing from the app),
  and the sync tolerance actually enforces the intended 10 minutes
  (upstream's ``rtol=10`` made the check unable to fire).
- ``verbose`` prints are dropped; out-of-window clamping still issues
  :func:`warnings.warn`, now under the dedicated :class:`CohowebWarning`
  category so the engine can pick these out of astropy's/hapiclient's own
  warnings (the engine surfaces the clamped window via :attr:`~_pva.base.
  engines.spacecraft.SpacecraftEngine.last_warnings`).
- ``hapiclient`` imports lazily and is optional: ephemeris-only use
  needs no HAPI at all, and the in-situ path raises a clear
  :class:`CohowebError` when the package is missing.
- Both ``hapi(...)`` calls drop upstream's ``logging=True`` argument
  (hapiclient's own console logging); this module raises
  :class:`CohowebError` / lets failures propagate to the engine
  boundary instead.
- :data:`SPACECRAFT_CHOICES` / :data:`SCID_CHOICES` are derived from
  :data:`SCKEYS` rather than duplicated as literal sets.
- ``_clamp_window`` and ``_hour_chunks`` are extracted as their own
  functions (upstream inlines the arithmetic); ``_hour_chunks``' last
  chunk now ends exactly at the window's end instead of one hour past
  it (an overshoot upstream and an earlier version of this file
  carried, padding every in-situ fetch with a spurious trailing NaN
  point — see its docstring).
- The velocity-component dispatch (``vr``/``vt``/``vp``) uses plain
  ``if`` rather than upstream's ``match``.
- Container literals that never change (:data:`SCKEYS`, the
  quantity-regex maps) are ``MappingProxyType``/``frozenset`` rather
  than plain ``dict``/``set``.
- ``check_jpl_timerange`` and its ``_extract_time_from_jpl_error``
  helper (an unused, best-effort Horizons-error-text probe) are
  dropped as dead code.

Upstream TODO carried over: the HGI->HCI->HGC transformation in
:func:`clean_hapi_ephemeris` uses two acknowledged fudge factors
(+1.397 deg longitude for the J1900/J2000 epoch gap; -0.11 deg
colatitude approximating a non-constant 0.11-0.2 deg offset).  They
affect only the HAPI-ephemeris spacecraft (helios1/2, pioneerv).

Network endpoints: CDAWeb HAPI (:data:`SERVER`, hourly merged
mag+plasma datasets) and JPL Horizons (via sunpy's
``get_horizons_coord``, which POSTs to the Horizons API directly --
this sunpy no longer uses astroquery).
"""

from __future__ import annotations

import re
from collections import namedtuple
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from warnings import warn

import astropy.coordinates
import astropy.units as u
import numpy as np
import pandas
from astropy.table import QTable, vstack
from astropy.time import Time
from numpy.lib import recfunctions as rf
from sunpy.coordinates import frames, get_horizons_coord

try:  # optional: only the in-situ data path needs it
    from hapiclient import hapi
except ImportError:  # pragma: no cover - exercised via _require_hapi
    hapi = None


class CohowebError(RuntimeError):
    """A fetch-layer failure.

    The vendor layer imports nothing from the app (keeping it free of
    import cycles); the Spacecraft engine's ``call`` boundary wraps
    this — like any other exception — in ``EngineError``.
    """


class CohowebWarning(UserWarning):
    """A clamp/adjustment warning issued by this module.

    :func:`_clamp_window`'s ``warn`` calls use ``stacklevel=3`` so the
    warning's reported source location is the caller two frames up
    (typically the Spacecraft engine's ``call``), not this module --
    which makes filtering captured warnings by file/module unreliable.
    A dedicated category lets :meth:`~_pva.base.engines.spacecraft.
    SpacecraftEngine.call` pick out exactly these warnings (and none of
    astropy's or hapiclient's) by ``category`` instead.
    """


__all__ = [
    "ApiKeys",
    "SCKEYS",
    "QUANTITY_CHOICES",
    "SPACECRAFT_CHOICES",
    "SCID_CHOICES",
    "VELSET",
    "PHYS_UNITS",
    "SERVER",
    "SUFFIX",
    "INPUT_DATE_FORMAT",
    "JPL_CHUNK_SIZE",
    "CohowebError",
    "CohowebWarning",
    "MetaData",
    "enable_coho_units",
    "get_position_from_horizons",
    "fetch_jpl_times_ephemeris",
    "fetch_jpl_hourly_ephemeris",
    "clean_hapi_times",
    "clean_hapi_ephemeris",
    "floor_and_cast_ephemeris_time_series",
    "fetch_spacecraft_meta_data",
    "fetch_raw_spacecraft_data",
    "fetch_clean_spacecraft_data",
    "fetch_clean_spacecraft_ephemeris",
]

SERVER = "https://cdaweb.gsfc.nasa.gov/hapi"
SUFFIX = "_COHO1HR_MERGED_MAG_PLASMA"
HAPI_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"
INPUT_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"
TIMESTAMP_FORMAT_MS = "%Y-%m-%dT%H:%M:%S.%f"  # psipytools helpers, inlined
JPL_CHUNK_SIZE = 43800  # hours per Horizons request (5 years)

ApiKeys = namedtuple("ApiKeys", ["hapi", "jpl", "name", "jplt0", "jplt1"])

#: Spacecraft key -> archive identifiers and availability window.
#: ``hapi`` is the CDAWeb dataset prefix (None: no in-situ data);
#: ``jpl`` the Horizons body id (None: ephemeris comes from HAPI);
#: ``jplt0``/``jplt1`` bound the Horizons window.
SCKEYS = MappingProxyType(
    {
        "omni": ApiKeys(
            "OMNI", 31, "OMNI", datetime(1900, 1, 2, 0), datetime(2150, 12, 31, 23)
        ),
        "psp": ApiKeys(
            "PSP", -96, "Parker", datetime(2018, 8, 12, 9), datetime(2029, 1, 31, 23)
        ),
        "solo": ApiKeys(
            "SOLO",
            -144,
            "Solar Orbiter",
            datetime(2020, 2, 10, 5),
            datetime(2030, 11, 20, 2),
        ),
        "stereoa": ApiKeys(
            "STA",
            -234,
            "Stereo Ahead",
            datetime(2006, 10, 26, 1),
            datetime(2026, 4, 29, 0),
        ),
        "stereob": ApiKeys(
            "STB",
            -235,
            "Stereo Behind",
            datetime(2006, 10, 26, 2),
            datetime(2024, 10, 25, 23),
        ),
        "ulysses": ApiKeys(
            "UY", -55, "Ulysses", datetime(1990, 10, 6, 20), datetime(2049, 12, 31, 23)
        ),
        "voyager1": ApiKeys(
            "VOYAGER1",
            -31,
            "Voyager 1",
            datetime(1977, 9, 5, 14),
            datetime(2099, 12, 31, 23),
        ),
        "voyager2": ApiKeys(
            "VOYAGER2",
            -32,
            "Voyager 2",
            datetime(1977, 8, 20, 16),
            datetime(2099, 12, 31, 23),
        ),
        "pioneer10": ApiKeys(
            "PIONEER10",
            -23,
            "Pioneer 10",
            datetime(1972, 3, 3, 3),
            datetime(2049, 12, 31, 23),
        ),
        "pioneer11": ApiKeys(
            "PIONEER11",
            -24,
            "Pioneer 11",
            datetime(1973, 4, 6, 3),
            datetime(2049, 12, 31, 23),
        ),
        "pioneerv": ApiKeys("PIONEERVENUS", None, "Pioneer Venus 12", None, None),
        "helios1": ApiKeys("HELIOS1", None, "Helios 1", None, None),
        "helios2": ApiKeys("HELIOS2", None, "Helios 2", None, None),
        "soho": ApiKeys(
            None, -21, "SOHO", datetime(1995, 12, 2, 1), datetime(2049, 12, 31, 23)
        ),
        "bepi": ApiKeys(
            None,
            -121,
            "Bepi Colombo",
            datetime(2018, 10, 20, 3),
            datetime(2027, 4, 6, 23),
        ),
        "maven": ApiKeys(
            None, -202, "MAVEN", datetime(2013, 11, 19, 20), datetime(2026, 2, 28, 23)
        ),
        "messenger": ApiKeys(
            None, -236, "MESSENGER", datetime(2004, 8, 3, 8), datetime(2015, 5, 1, 17)
        ),
        "sdo": ApiKeys(
            None,
            -136395,
            "Solar Dynamics Observatory",
            datetime(2010, 2, 11, 6),
            datetime(2026, 3, 8, 1),
        ),
        "goes_17": ApiKeys(
            None,
            -143226,
            "GOES-17",
            datetime(2018, 3, 1, 16),
            datetime(2026, 2, 26, 14),
        ),
        "mlso": ApiKeys(
            None,
            399,
            "Mauna Loa Solar Observatory",
            datetime(2018, 11, 28, 21),
            datetime(2024, 4, 9, 21),
        ),
        "mercury": ApiKeys(None, 199, "Mercury", None, None),
        "venus": ApiKeys(None, 299, "Venus", None, None),
        "earth": ApiKeys(None, 399, "Earth", None, None),
    }
)

# -- HAPI parameter-name matching -------------------------------------------
# The archives name variables inconsistently across missions; canonical
# quantity names map to regexes over HAPI parameter names.  Note the
# deliberate axis relabel: HAPI BN -> canonical bt, HAPI BT -> bp.

B_QUANTITIES = MappingProxyType(
    {
        "br": r"\b[Bb][Rr]\b",
        "bt": r"\b[Bb][Nn]\b",
        "bp": r"\b[Bb][Tt]\b",
    }
)

V_QUANTITIES = MappingProxyType(
    {
        "flow_speed": r"\b[Vv]\b|\b([Pp]lasma|[Pp]roton|[Ff]low)([Ff]low)?[Ss]peed\b",
        "flow_elev": r"\blat\b|\b[Ee]lev[Aa]ngle\b|\b[Ff]low_?[Tt]heta\b",
        "flow_azim": r"\blon\b|\b[Aa]zimuth[Aa]ngle\b|\b[Ff]low_?[Ll]on\b",
    }
)

SCALAR_QUANTITIES = MappingProxyType(
    {
        "rho": r"\bN\b|\b([Pp]roton|[Pp]lasma)[Dd]ensity\b",
        "t": r"\bT\b|\b([Pp]roton|[Pp]lasma)[Tt]emp([Ll]arge)?\b",
    }
)

POSITION_QUANTITIES = MappingProxyType(
    {
        "pos_hci_r": r"([Rr]adial|[Hh]eliocentric)[Dd]istance",
        "pos_hgi_lat": r"[Hh]eliographic[Ll]atitude",
        "pos_hgi_lon": r"[Hh]eliographic[Ll]ongitude",
    }
)

BASE_QUANTITIES = MappingProxyType(
    {
        "time": r"[Tt]ime",
    }
)

QUANTITIES = MappingProxyType(
    {
        **BASE_QUANTITIES,
        **V_QUANTITIES,
        **B_QUANTITIES,
        **SCALAR_QUANTITIES,
    }
)

#: The measured quantities a data fetch can request.
QUANTITY_CHOICES = frozenset(
    {"br", "bt", "bp", "vr", "vt", "vp", "rho", "t", "flow_speed"}
)
#: Spacecraft with in-situ data (a HAPI key).
SPACECRAFT_CHOICES = frozenset(k for k, v in SCKEYS.items() if v.hapi is not None)
#: Every body with a usable ephemeris source (HAPI or JPL).
SCID_CHOICES = frozenset(SCKEYS.keys())
VELSET = frozenset({"vr", "vt", "vp"})

#: Canonical physical units per quantity (the target units of
#: psipytools' ``to_phys`` normalization map, inlined).
PHYS_UNITS: MappingProxyType[str, u.UnitBase] = MappingProxyType(
    {
        "br": u.G,
        "bt": u.G,
        "bp": u.G,
        "vr": u.km / u.s,
        "vt": u.km / u.s,
        "vp": u.km / u.s,
        "flow_speed": u.km / u.s,
        "rho": u.cm**-3,
        "t": u.MK,
    }
)


# -- unit aliases (explicit, idempotent) ------------------------------------


def enable_coho_units() -> None:
    """Register the unit aliases the COHOweb unit strings need.

    The archives spell units as ``'Deg K'``, ``'N/cm3'``, ``'Deg'`` --
    none of which astropy parses.  Upstream registers the aliases at
    import; here the mutation of astropy's global unit registry is an
    explicit call (the Spacecraft engine's ``build()``), safe to repeat.
    """
    # A function attribute rather than a `global`-mutated module
    # variable -- the state this idempotency guard needs belongs to
    # the function, not the module namespace.
    if enable_coho_units.done:
        return
    t_alias = u.def_unit(["deg K", "Deg K", "DEG K"], u.K)
    rho_alias = u.def_unit(["N/cm3", "protons/cm3", "n/cc"], 1 / u.cm**3)
    deg_alias = u.def_unit(["Deg"], u.deg)
    u.add_enabled_units([t_alias, rho_alias, deg_alias])
    enable_coho_units.done = True


enable_coho_units.done = False


def _require_hapi() -> None:
    if hapi is None:
        raise CohowebError(
            "the in-situ data path needs the 'hapiclient' package, which "
            "is not installed (ephemeris fetches do not)"
        )


@dataclass
class MetaData:
    """One spacecraft's HAPI dataset metadata (upstream shape)."""

    sc: str
    t0: datetime
    t1: datetime
    meta_: dict
    ephem_: dict | None


# -- JPL Horizons ------------------------------------------------------------


def get_position_from_horizons(body, time="now", **kwargs):
    """Body positions from JPL Horizons as a ``QTable``.

    Trimmed from ``psipytools.data.ephemeris``: this app always wants
    the Carrington frame with the body as its own observer, represented
    as rtp (r in R_sun, colatitude/longitude in rad) -- the coordinate
    convention -- so only that path is vendored.

    Parameters
    ----------
    body : str or int
        JPL Horizons body identifier (e.g. ``-96`` for Parker).
    time : str, datetime, array, or dict
        A time, array of times, or ``{'start','stop','step'}`` range
        accepted by ``sunpy.coordinates.get_horizons_coord``.
    """
    query_date = Time.now().strftime(TIMESTAMP_FORMAT_MS)
    coord_stony = get_horizons_coord(body=body, time=time, **kwargs)
    frame = frames.HeliographicCarrington(observer="self")
    coord = coord_stony.transform_to(frame)
    positions = coord.represent_as(astropy.coordinates.PhysicsSphericalRepresentation)
    names = ["time", "r", "t", "p"]
    columns = [
        coord.obstime,
        positions.r.to(u.R_sun),
        positions.theta.to(u.rad),
        positions.phi.to(u.rad),
    ]
    meta = {
        "source": "jpl_horizons",
        "query_date": query_date,
        "body": body,
        "frame_name": frame.name,
        "observer": "self",
    }
    if coord.shape == ():  # a single scalar time
        columns = [[c] for c in columns]
    return QTable(columns, names=names, meta=meta)


def _hour_chunks(trange_hours: np.timedelta64):
    """``(lo, hi)`` timedelta pairs splitting a window into
    :data:`JPL_CHUNK_SIZE`-hour Horizons requests (upstream chunking,
    with the arithmetic kept in timedelta64 — mixing bare ints is a
    numpy deprecation).

    The last pair's ``hi`` lands exactly on ``trange_hours``:
    an earlier version of this file (and upstream) computed ``hi =
    min(start + step - 1, trange_hours + 1)``, which overshot the
    window by one hour on every fetch — for in-situ data, one HAPI-less
    hour beyond the requested end, padded as a spurious trailing NaN
    point by :func:`_synchronize_hapi_data_with_ephemeris`.
    """
    step = np.timedelta64(JPL_CHUNK_SIZE, "h")
    one = np.timedelta64(1, "h")
    zero = np.timedelta64(0, "h")
    starts = np.arange(zero, trange_hours, step)
    if not starts.size:  # a degenerate (t0 == t1) window
        starts = np.array([zero])
    ends = np.minimum(starts + step - one, trange_hours)
    return zip(starts, ends)


def fetch_jpl_times_ephemeris(sc: str, times: Iterable):
    return get_position_from_horizons(SCKEYS[sc].jpl, time=times)


def fetch_jpl_hourly_ephemeris(sc: str, t0: datetime, t1: datetime):
    return get_position_from_horizons(
        SCKEYS[sc].jpl, time={"start": t0, "stop": t1, "step": "1h"}
    )


# -- time-axis helpers -------------------------------------------------------


def clean_hapi_times(times, res: str = "s"):
    return np.char.rstrip(times.astype("U"), "Z").astype(f"datetime64[{res}]")


def floor_and_cast_ephemeris_time_series(ephemeris, res: str = "m"):
    return (
        (
            ephemeris["time"]
            .to_datetime(leap_second_strict="silent")
            .astype("datetime64[ns]")
            + np.timedelta64(10, "m")
        )
        .astype("datetime64[h]")
        .astype(f"datetime64[{res}]")
    )


def clean_hapi_ephemeris(times, pos_hci_r, pos_hgi_lat, pos_hgi_lon, sc=None):
    # Upstream TODO carried over: codify transformations from HGI to
    # HCI to HGC.  The +1.397 deg longitude shift bridges the J1900
    # epoch (HGI) vs the J2000 epoch (HCI); the -0.11 deg colatitude
    # shift approximates the non-constant HCI<->HGC latitude offset
    # (actual value 0.11-0.2 deg, position/time dependent).
    times = clean_hapi_times(times)
    pos_hci = astropy.coordinates.SkyCoord(
        lon=pos_hgi_lon * u.deg + (1.397 * u.deg),
        lat=pos_hgi_lat * u.deg,
        distance=pos_hci_r * u.AU,
        obstime=times,
        frame=frames.HeliocentricInertial,
    )
    pos_carr = pos_hci.transform_to(frames.HeliographicCarrington(observer="self"))
    positions = pos_carr.represent_as(
        astropy.coordinates.PhysicsSphericalRepresentation
    )
    meta = {
        "source": "hapi",
        "query_date": Time.now().strftime(TIMESTAMP_FORMAT_MS),
        "body": sc,
        "frame_name": "heliographic_carrington",
    }
    names = ["time", "r", "t", "p"]
    columns = [
        pos_carr.obstime,
        positions.r.to(u.R_sun),
        positions.theta.to(u.rad) - astropy.coordinates.Angle(0.11 * u.degree),
        positions.phi.to(u.rad),
    ]
    return QTable(columns, names=names, meta=meta)


def _synchronize_hapi_data_with_ephemeris(sc, hapi_data, meta_data, ephemeris):
    """Reconcile the HAPI and ephemeris time axes.

    Pads HAPI rows with NaN where ephemeris exists without data, and
    issues extra Horizons calls where data exists without ephemeris.
    Raises :class:`CohowebError` (upstream: ``assert``) if the axes
    still disagree beyond 10 minutes.
    """
    ephem_dt64 = floor_and_cast_ephemeris_time_series(ephemeris)
    hapi_dt64 = clean_hapi_times(hapi_data[meta_data["time"]["name"]], "m")

    ephem_not_in_hapi = np.where(np.isin(ephem_dt64, hapi_dt64, invert=True))[0]
    hapi_not_in_ephem = np.where(np.isin(hapi_dt64, ephem_dt64, invert=True))[0]

    if np.any(ephem_not_in_hapi):
        filler = np.full((len(ephem_not_in_hapi)), np.nan, dtype=hapi_data.dtype)
        filler[meta_data["time"]["name"]] = ephem_dt64[ephem_not_in_hapi].astype("S24")
        synced_hapi = np.concatenate([hapi_data, filler], axis=0)
    else:
        synced_hapi = hapi_data
    synced_hapi = rf.append_fields(
        synced_hapi,
        names="dt64",
        usemask=False,
        dtypes="datetime64[ns]",
        data=clean_hapi_times(synced_hapi[meta_data["time"]["name"]]),
    )
    if np.any(hapi_not_in_ephem):
        filler_rows = fetch_jpl_times_ephemeris(sc, hapi_dt64[hapi_not_in_ephem])
        synced_ephemeris = vstack([ephemeris, filler_rows], metadata_conflicts="silent")
    else:
        synced_ephemeris = QTable(ephemeris)

    synced_hapi.sort(order="dt64")
    synced_ephemeris.sort("time")
    # Upstream passes rtol=10, which makes the relative term dwarf the
    # epoch minute-counts being compared -- the check could never fire.
    # rtol=0 enforces the intended absolute 10-minute tolerance.
    aligned = np.all(
        np.isclose(
            synced_ephemeris["time"]
            .to_value("datetime64", subfmt="date_hm")
            .astype(int),
            synced_hapi["dt64"].astype("datetime64[m]").astype(int),
            atol=10,
            rtol=0,
        )
    )
    if not aligned:
        raise CohowebError(
            f"{sc}: HAPI data and ephemeris time axes could not be "
            "aligned (the archives disagree beyond the 10-minute "
            "tolerance)"
        )
    return synced_hapi, synced_ephemeris


# -- HAPI metadata and data --------------------------------------------------


def fetch_spacecraft_meta_data(sc: str, quantities=None):
    """Dataset metadata for ``sc``: the availability window plus the
    regex-matched parameter-name maps for the requested quantities."""
    _require_hapi()
    if sc not in SCKEYS:
        raise CohowebError(f"{sc} is not a member of {set(SCKEYS.keys())}")
    if not SCKEYS[sc].hapi:
        raise CohowebError(f"{sc} does not have a hapi API key")
    meta = hapi(SERVER, SCKEYS[sc].hapi + SUFFIX)
    meta_maps: dict = {}
    ephem_maps: dict = {}  # position params (HAPI-ephemeris spacecraft)
    if not quantities:
        q_expressions = set(QUANTITIES.items())
    else:
        pairs = [*BASE_QUANTITIES.items()]
        quantities = {quantities} if isinstance(quantities, str) else set(quantities)
        if VELSET & quantities:
            pairs.extend(V_QUANTITIES.items())
            quantities -= VELSET | {"flow_speed"}
        for q in quantities:
            pairs.append((q, QUANTITIES[q]))
        q_expressions = set(pairs)

    for var in meta["parameters"]:
        for k, v in q_expressions:
            if re.search(v, var["name"]):
                meta_maps[k] = var
        if SCKEYS[sc].jpl is None:
            for k, v in POSITION_QUANTITIES.items():
                if re.search(v, var["name"]):
                    ephem_maps[k] = var
    return MetaData(
        sc,
        datetime.strptime(meta["startDate"], HAPI_DATE_FORMAT).replace(tzinfo=None),
        datetime.strptime(meta["stopDate"], HAPI_DATE_FORMAT).replace(tzinfo=None),
        meta_maps,
        ephem_maps if SCKEYS[sc].jpl is None else None,
    )


def _clamp_window(t0, t1, lo: datetime | None, hi: datetime | None):
    """The upstream clamp: parse strings, clamp to [lo, hi] with a
    warning, swap a reversed range.

    Adaptation: upstream assumes a known window, but the planet entries
    carry ``jplt0/jplt1 = None`` (Horizons has no meaningful bounds for
    them) -- with an unknown bound the corresponding time is required,
    and no clamping happens against that side.
    """
    trange = {"t0": lo, "t1": hi}
    for value, name in zip((t0, t1), ("t0", "t1")):
        match value:
            case str():
                trange[name] = datetime.strptime(value, INPUT_DATE_FORMAT)
            case datetime():
                trange[name] = value
    if trange["t0"] is None or trange["t1"] is None:
        raise CohowebError(
            "no availability window is known for this body; provide "
            "both t0 and t1 explicitly"
        )
    if lo is None or hi is None:
        if trange["t0"] > trange["t1"]:
            trange["t0"], trange["t1"] = trange["t1"], trange["t0"]
            warn(
                "Start time is >= end time; swapping values",
                CohowebWarning,
                stacklevel=3,
            )
        return trange
    if trange["t0"] < lo or trange["t0"] > hi:
        trange["t0"] = lo
        warn(
            "Provided start time is outside spacecraft data availability "
            f"window; setting to {lo.isoformat()}",
            CohowebWarning,
            stacklevel=3,
        )
    if trange["t1"] < lo or trange["t1"] > hi:
        trange["t1"] = hi
        warn(
            "Provided end time is outside spacecraft data availability "
            f"window; setting to {hi.isoformat()}",
            CohowebWarning,
            stacklevel=3,
        )
    if trange["t0"] > trange["t1"]:
        trange["t0"], trange["t1"] = trange["t1"], trange["t0"]
        warn(
            "Start time is >= end time; swapping values",
            CohowebWarning,
            stacklevel=3,
        )
    return trange


def fetch_raw_spacecraft_data(sc: str, t0=None, t1=None, quantities=None):
    """The raw fetch: HAPI variables plus the ephemeris (JPL for
    spacecraft with a Horizons id, HAPI positions otherwise)."""
    _require_hapi()
    meta_data = fetch_spacecraft_meta_data(sc, quantities)
    trange = _clamp_window(t0, t1, meta_data.t0, meta_data.t1)
    if SCKEYS[sc].jpl is not None:
        trange["t0"] = max(SCKEYS[sc].jplt0, trange["t0"])
        trange["t1"] = min(SCKEYS[sc].jplt1, trange["t1"])
    trange["t0"] = pandas.to_datetime(trange["t0"]).ceil("h").to_pydatetime()
    trange["t1"] = pandas.to_datetime(trange["t1"]).floor("h").to_pydatetime()

    hapi_data, *_ = hapi(
        SERVER,
        SCKEYS[sc].hapi + SUFFIX,
        ",".join(v["name"] for v in meta_data.meta_.values()),
        trange["t0"].isoformat(),
        trange["t1"].isoformat(),
        usecache=True,
    )
    if SCKEYS[sc].jpl is None:
        hapi_ephemeris, *_ = hapi(
            SERVER,
            SCKEYS[sc].hapi + SUFFIX,
            ",".join(v["name"] for v in meta_data.ephem_.values()),
            trange["t0"].isoformat(),
            trange["t1"].isoformat(),
            usecache=True,
        )
        for k in POSITION_QUANTITIES:
            fill = float(meta_data.ephem_[k]["fill"])
            mask = hapi_ephemeris[meta_data.ephem_[k]["name"]] == fill
            hapi_data, hapi_ephemeris = hapi_data[~mask], hapi_ephemeris[~mask]
        ephemeris = clean_hapi_ephemeris(
            hapi_ephemeris[meta_data.meta_["time"]["name"]],
            hapi_ephemeris[meta_data.ephem_["pos_hci_r"]["name"]],
            hapi_ephemeris[meta_data.ephem_["pos_hgi_lat"]["name"]],
            hapi_ephemeris[meta_data.ephem_["pos_hgi_lon"]["name"]],
            sc=sc,
        )
    else:
        times = clean_hapi_times(hapi_data[meta_data.meta_["time"]["name"]][[0, -1]])
        trange_hours = (times[1] - times[0]).astype("timedelta64[h]")
        ephemeris = vstack(
            [
                fetch_jpl_hourly_ephemeris(sc, times[0] + lo, times[0] + hi)
                for lo, hi in _hour_chunks(trange_hours)
            ],
            metadata_conflicts="silent",
        )
    return hapi_data, meta_data.meta_, ephemeris


def fetch_clean_spacecraft_data(sc: str, t0=None, t1=None, quantities=None):
    """The in-situ entry point: a ``QTable`` with ``time``,
    ``pos_r/t/p`` and the requested quantities in physical units,
    time-synchronized with the trajectory."""
    enable_coho_units()
    hapi_data, meta_maps, ephemeris = fetch_raw_spacecraft_data(sc, t0, t1, quantities)
    hapi_data, ephemeris = _synchronize_hapi_data_with_ephemeris(
        sc, hapi_data, meta_maps, ephemeris
    )

    clean_data = QTable()
    clean_data["time"] = ephemeris["time"]
    for pos in "rtp":
        clean_data[f"pos_{pos}"] = ephemeris[pos]

    if isinstance(quantities, str):
        quantities = {quantities}
    elif quantities is None:
        quantities = set(QUANTITY_CHOICES)
    else:
        quantities = set(quantities)

    for md in meta_maps.keys() - {"time"}:
        column = hapi_data[meta_maps[md]["name"]]
        column[column == float(meta_maps[md]["fill"])] = np.nan
    for q in quantities & {"br", "bt", "bp", "rho"}:
        clean_data[q] = (
            hapi_data[meta_maps[q]["name"]] * u.Unit(meta_maps[q]["units"])
        ).to(PHYS_UNITS[q])
    if "t" in quantities:
        clean_data["t"] = (hapi_data[meta_maps["t"]["name"]] * u.Unit("deg K")).to(
            PHYS_UNITS["t"]
        )
    if "flow_speed" in quantities:
        clean_data["flow_speed"] = (
            hapi_data[meta_maps["flow_speed"]["name"]]
            * u.Unit(meta_maps["flow_speed"]["units"])
        ).to(PHYS_UNITS["flow_speed"])
    if quantities & VELSET:
        speed = (
            hapi_data[meta_maps["flow_speed"]["name"]]
            * u.Unit(meta_maps["flow_speed"]["units"])
        ).to(PHYS_UNITS["vr"])
        elev = (
            hapi_data[meta_maps["flow_elev"]["name"]]
            * u.Unit(meta_maps["flow_elev"]["units"])
        ).to(u.rad)
        azim = (
            hapi_data[meta_maps["flow_azim"]["name"]]
            * u.Unit(meta_maps["flow_azim"]["units"])
        ).to(u.rad)
        if "vr" in quantities:
            clean_data["vr"] = speed * np.cos(elev)
        if "vt" in quantities:
            clean_data["vt"] = speed * np.sin(elev) * np.cos(azim)
        if "vp" in quantities:
            clean_data["vp"] = speed * np.sin(azim) * np.cos(elev)
    return clean_data


def fetch_clean_spacecraft_ephemeris(sc: str, t0=None, t1=None):
    """The pure-ephemeris entry point (no HAPI): hourly Carrington
    trajectory from Horizons as ``time`` + ``pos_r/t/p``."""
    if sc not in SCKEYS:
        raise CohowebError(f"{sc} is not a member of {set(SCKEYS.keys())}")
    if not SCKEYS[sc].jpl:
        raise CohowebError(f"{sc} does not have a jpl API key")

    trange = _clamp_window(t0, t1, SCKEYS[sc].jplt0, SCKEYS[sc].jplt1)
    trange["t0"] = pandas.to_datetime(trange["t0"]).ceil("h")
    trange["t1"] = pandas.to_datetime(trange["t1"]).floor("h")
    trange_hours = np.timedelta64(trange["t1"] - trange["t0"]).astype("timedelta64[h]")
    ephemeris = vstack(
        [
            fetch_jpl_hourly_ephemeris(sc, trange["t0"] + lo, trange["t0"] + hi)
            for lo, hi in _hour_chunks(trange_hours)
        ],
        metadata_conflicts="silent",
    )

    clean_data = QTable()
    clean_data["time"] = ephemeris["time"]
    for pos in "rtp":
        clean_data[f"pos_{pos}"] = ephemeris[pos]
    return clean_data
