"""SpacecraftEngine: the remote-archive engine (SCHEMA, Generators).

Wraps the vendored COHOweb/Horizons fetch layer
(:mod:`_pva.vendor.cohoweb`) behind the Engine contract.  Three
routines, all yielding a :class:`~_pva.base.dataset.StackDataset`
of Carrington-frame trajectory points:

- ``ephemeris(t0, t1, cache)`` — the hourly orbit track from JPL
  Horizons; a monotonic ``time`` **scale** (MJD, days -- not a value
  array).
- ``data(t0, t1, quantities, cache)`` — in-situ measurements from
  CDAWeb/HAPI attached as value arrays on the trajectory points, converted
  to physical units and time-synchronized on fetch; ``time`` attaches
  as the stack's time scale, alongside the measured value arrays.
- ``read(component, time_mode, time, t_start, t_end, cache)`` (the
  merged Spacecraft generator + Spacecraft Read materializer) —
  the SampleSpec-selected rows (:meth:`SampleSpec.requested_mjd` /
  :func:`~_pva.base.timeaxis.snap_nearest`, row *selection*, never
  resampling) of whichever single underlying ``ephemeris``/``data``
  fetch serves this engine's configured :attr:`quantities`, narrowed
  again by ``time_mode`` (``'all'`` keeps every sampled row, ``'instant'``
  keeps the one nearest ``time`` (:func:`~_pva.base.stacktime.instant`),
  ``'window'`` keeps ``[t_start, t_end]`` inclusive
  (:func:`~_pva.base.stacktime.window_mask`)) and by ``component``
  (``None`` -- everything; ``'ephemeris'`` -- points only; a quantity
  name -- points + that quantity); the time scale always rides along.
  An in-memory :attr:`_memo` (keyed like the fetch cache path)
  means several Spacecraft Read nodes reading different dots off one
  Spacecraft share a single underlying fetch per evaluation pass.

``build()`` does no network work (the laziness contract) — it only
registers the archive unit aliases.  Fetch results are cached locally
as ``.npz`` under ``<PVA home>/cache/spacecraft`` (SCHEMA: "fetched
responses are cached locally"); the routine's ``cache`` flag gates both
read and write, and tests inject ``cache_dir``.  Determinism holds for
identical inputs *given* the archives (or the cache) — the network
analog of "the referenced files are available" (Rule 7).

No interrupt support: the underlying HTTP calls block with no kill
handle, so a long fetch occupies the worker thread until it returns
(the GUI stays live; the pass queue waits).
"""

from __future__ import annotations

import hashlib
import os
import warnings
from pathlib import Path
from typing import Any, ClassVar

import astropy.units as u
import numpy as np

from ...vendor.cohoweb import (
    CohowebWarning,
    INPUT_DATE_FORMAT,
    PHYS_UNITS,
    QUANTITY_CHOICES,
    SCKEYS,
    SPACECRAFT_CHOICES,
    enable_coho_units,
    fetch_clean_spacecraft_data,
    fetch_clean_spacecraft_ephemeris,
)
from .. import stacktime
from ..dataset import StackDataset
from ..errors import EngineError, PvaError
from ..paths import cache_dir
from ..primitives import iso_from_mjd, mjd_from_iso
from ..registries import register_engine
from ..summary import ComponentSummary, PayloadSummary
from ..timeaxis import SampleSpec, SNAP_TOLERANCE_DAYS, snap_nearest
from .abc import Engine

__all__ = [
    "CANONICAL_QUANTITIES",
    "default_cache_dir",
    "ROUTINES",
    "SpacecraftEngine",
]

#: The materialization routines.
ROUTINES: tuple[str, ...] = ("ephemeris", "data", "read")

#: Value order for data stacks (the first present quantity is the
#: stack's render-coloring default).
CANONICAL_QUANTITIES: tuple[str, ...] = (
    "br",
    "bt",
    "bp",
    "vr",
    "vt",
    "vp",
    "rho",
    "t",
    "flow_speed",
)


def default_cache_dir() -> Path:
    """The default fetch-cache location, under the PVA home's
    ``cache/`` subfolder (tests inject ``cache_dir`` instead)."""
    return cache_dir() / "spacecraft"


def _take(stack: StackDataset, indices: np.ndarray) -> StackDataset:
    """A plain-constructor row selection: ``stack``'s points, every
    value array, and its time scale (when present), indexed by
    ``indices`` (``'read'``'s own row-selection helper, module
    docstring -- never a blend, never an interpolation)."""
    idx = np.asarray(indices)
    return StackDataset(
        r=stack.r[idx],
        t=stack.t[idx],
        p=stack.p[idx],
        values={name: value[idx] for name, value in stack.values.items()},
        time=stack.time[idx] if stack.time is not None else None,
    )


@register_engine("spacecraft")
class SpacecraftEngine(Engine):
    """Remote-archive fetches for one spacecraft.

    Parameters
    ----------
    sc : str
        The spacecraft key — must be in
        :data:`~_pva.vendor.cohoweb.SCKEYS`.
    spec : SampleSpec, optional
        The Spacecraft generator's own row-selection spec (SCHEMA);
        required only by the ``'read'`` routine -- a direct
        ``'ephemeris'``/``'data'`` call (e.g. from a test) needs none.
    quantities : tuple of str, optional
        The in-situ quantities ``'read'``/its underlying ``'data'`` fetch
        serve, canonical order; blank means "ephemeris only".
    cache_dir : path-like, optional
        The fetch-cache directory; defaults to
        :func:`default_cache_dir`.

    Raises
    ------
    EngineError
        On an unknown spacecraft key, an unknown quantity, or a non-empty
        ``quantities`` for a spacecraft with no HAPI (in-situ) key.
    """

    __slots__ = (
        "_sc",
        "_cache_dir",
        "_last_warnings",
        "_cache_read_failed",
        "_spec",
        "_quantities",
        "_memo",
    )

    subtype: ClassVar[str] = "spacecraft"
    supports_interrupt: ClassVar[bool] = False

    def __init__(
        self,
        sc: str,
        *,
        spec: SampleSpec | None = None,
        quantities: tuple[str, ...] = (),
        cache_dir: os.PathLike[str] | str | None = None,
    ) -> None:
        super().__init__()
        if sc not in SCKEYS:
            raise EngineError(
                f"unknown spacecraft {sc!r}; expected one of {sorted(SCKEYS)}"
            )
        self._sc = str(sc)
        self._cache_dir = Path(
            cache_dir if cache_dir is not None else default_cache_dir()
        ).expanduser()
        self._last_warnings: tuple[str, ...] = ()
        self._cache_read_failed = False
        self._spec = spec
        self._quantities = self._validated_quantities(quantities)
        self._memo: dict[tuple[Any, ...], tuple[StackDataset, tuple[str, ...]]] = {}

    def _validated_quantities(self, quantities: tuple[str, ...]) -> tuple[str, ...]:
        """Validate ``quantities`` (the Spacecraft generator's own
        MULTICHOICE selection) against :data:`QUANTITY_CHOICES`, ordered
        by :data:`CANONICAL_QUANTITIES`.

        Raises
        ------
        EngineError
            On an unknown quantity name, or a non-empty selection for a
            spacecraft with no HAPI key (:attr:`~_pva.vendor.cohoweb.
            ApiKeys.hapi` is ``None`` -- there is no in-situ archive to
            select quantities from).
        """
        if not quantities:
            return ()
        unknown = set(quantities) - QUANTITY_CHOICES
        if unknown:
            raise EngineError(
                f"unknown quantities {sorted(unknown)}; expected a subset of "
                f"{sorted(QUANTITY_CHOICES)}"
            )
        if SCKEYS[self._sc].hapi is None:
            raise EngineError(
                f"{self._sc!r} has no in-situ archive (HAPI key); it cannot "
                "serve any quantities"
            )
        return tuple(q for q in CANONICAL_QUANTITIES if q in quantities)

    # -- identity ----------------------------------------------------------

    @property
    def sc(self) -> str:
        """The spacecraft key this engine fetches for."""
        return self._sc

    @property
    def spec(self) -> SampleSpec | None:
        """The Spacecraft generator's row-selection spec (``None`` off an
        engine built for a direct ``ephemeris``/``data`` call, e.g. by a
        test -- ``call("read", ...)`` requires one)."""
        return self._spec

    @property
    def quantities(self) -> tuple[str, ...]:
        """The in-situ quantities this engine's ``read``/``data`` routines
        serve (canonical order); empty means "ephemeris only"."""
        return self._quantities

    @property
    def last_warnings(self) -> tuple[str, ...]:
        """Clamp/adjustment warning messages from the most recent
        :meth:`call`.  Populated when a requested ``t0``/``t1`` bound
        was clamped to the spacecraft's availability window (or swapped
        for being reversed); empty when nothing was clamped, or the
        result was served from the fetch cache.  Reset at the start of
        every call.  Only warnings of cohoweb's own :class:`~_pva.vendor.
        cohoweb.CohowebWarning` category are included -- any astropy or
        hapiclient warning issued during the same fetch is not."""
        return self._last_warnings

    # -- lifecycle ---------------------------------------------------------

    def build(self) -> None:
        """Register the archive unit aliases.  No network work happens
        here (laziness contract); idempotent."""
        if self._built:
            return
        enable_coho_units()
        self._built = True

    def dispose(self) -> None:
        """Nothing persistent to tear down (the in-memory fetch memo is
        dropped -- a later access refetches, absorbed by the disk cache
        when ``cache=True``).  Safe to call twice."""
        self._built = False
        self._memo = {}

    # -- materialization ---------------------------------------------------

    def call(self, routine_name: str, **kwargs: Any) -> StackDataset:
        """Fetch a trajectory stack: ``'ephemeris'``, ``'data'``, or
        ``'read'``.

        Parameters
        ----------
        routine_name : {'ephemeris', 'data', 'read'}
            The fetch kind.  ``'read'`` is the Spacecraft Read
            materializer's own routine (:meth:`_call_read`) -- it composes
            an ``'ephemeris'``/``'data'`` fetch with this engine's own
            :attr:`spec`/:attr:`quantities` rather than taking a window or
            quantities directly.
        **kwargs
            ``'ephemeris'``/``'data'``'s forwarded dictionary:

            - ``t0``, ``t1`` (str, ISO-8601 ``YYYY-MM-DDTHH:MM:SS``) —
              the window; omitted bounds clamp to the spacecraft's
              availability window.
            - ``cache`` (bool) — read/write the local fetch cache.
            - ``quantities`` (list of str, data only) — the measured
              quantities; omitted means all of
              :data:`~_pva.vendor.cohoweb.QUANTITY_CHOICES`.

            ``'read'``'s forwarded dictionary: see :meth:`_call_read`.

        Returns
        -------
        StackDataset
            Points ``r [R_sun], t, p [rad]``; value arrays per routine.
            Any window bound clamped or swapped during the fetch is
            recorded on :attr:`last_warnings` (only warnings of
            cohoweb's own :class:`~_pva.vendor.cohoweb.CohowebWarning`
            category) rather than in the return value — a cache hit
            skips the fetch and leaves it empty.

        Raises
        ------
        EngineError
            On an unknown routine or parameter, a routine the
            spacecraft's archive keys cannot serve, an unparseable
            time, or a fetch failure.
        """
        if routine_name not in ROUTINES:
            raise EngineError(
                f"spacecraft engine has no routine {routine_name!r}; "
                f"expected one of {ROUTINES}"
            )
        if not self._built:
            self.build()
        self._last_warnings = ()  # reset per call

        if routine_name == "read":
            return self._call_read(**kwargs)

        t0 = kwargs.pop("t0", None)
        t1 = kwargs.pop("t1", None)
        cache = bool(kwargs.pop("cache", False))
        quantities = kwargs.pop("quantities", None) if routine_name == "data" else None
        if kwargs:
            raise EngineError(f"{routine_name}: unknown parameters {sorted(kwargs)}")

        selected = self._selected_quantities(routine_name, quantities)
        self._check_keys(routine_name)

        return self._fetch(routine_name, t0, t1, selected, cache, memoize=False)

    # -- read (the merged Spacecraft generator + Spacecraft Read) ----------

    def _call_read(
        self,
        *,
        component: str | None = None,
        time_mode: str = "all",
        time: str | None = None,
        t_start: str | None = None,
        t_end: str | None = None,
        cache: bool = True,
    ) -> StackDataset:
        """``'read'``'s own routine body (module docstring): one canonical
        ``ephemeris``/``data`` fetch (memoized, :meth:`_fetch`), the
        generator's own :attr:`spec`-selected rows
        (:meth:`~_pva.base.timeaxis.SampleSpec.requested_mjd` ->
        :func:`~_pva.base.timeaxis.snap_nearest`), ``time_mode``'s own
        further narrowing, then ``component``'s value-array selection
        (``None`` -- everything; ``'ephemeris'`` -- points + time only; a
        quantity name -- points + that quantity + time).

        Raises
        ------
        EngineError
            If no :attr:`spec` is set; ``component`` names neither
            ``'ephemeris'`` nor a configured quantity; ``time_mode``
            is unknown; ``'window'`` selects no rows; or ``'instant'``'s
            ``time`` is missing or more than an hour from the sampled
            axis.
        """
        if self._spec is None:
            raise EngineError("spacecraft: 'read' requires a SampleSpec (spec=)")
        if time_mode not in ("all", "instant", "window"):
            raise EngineError(f"spacecraft read: unknown time_mode {time_mode!r}")
        quantities = self._quantities
        if component is not None and component != "ephemeris" and component not in quantities:
            raise EngineError(
                f"spacecraft read: unknown component {component!r}; expected "
                f"'ephemeris' or one of {sorted(quantities)}"
            )
        keys = SCKEYS[self._sc]
        if quantities and keys.hapi is not None:
            fetch_routine, fetch_quantities = "data", quantities
        elif keys.jpl is not None:
            fetch_routine, fetch_quantities = "ephemeris", ()
        elif keys.hapi is not None:
            # A hapi-only body (no Horizons id) with no quantities
            # selected: 'ephemeris' cannot serve it (_check_keys), so a
            # minimal 'data' fetch stands in for the trajectory alone --
            # its placeholder quantity is dropped below along with every
            # other unselected value.
            fetch_routine, fetch_quantities = "data", ("br",)
        else:  # pragma: no cover - every SCKEYS entry has hapi or jpl
            raise EngineError(f"{self._sc!r} has neither a JPL nor a HAPI archive key")

        t0, t1 = self._spec.window()
        base = self._fetch(fetch_routine, t0, t1, fetch_quantities, cache)
        # `_fetch` may have set clamp warnings of its own (the underlying
        # ephemeris/data call) -- preserve them alongside this call's own
        # row-selection warnings rather than overwriting.
        warns: list[str] = list(self._last_warnings)

        axis = base.time.value
        req = self._spec.requested_mjd(float(axis[0]), float(axis[-1]))
        if req is None:
            sample_idx = np.arange(len(axis))
        else:
            snap = snap_nearest(axis, req, tol=SNAP_TOLERANCE_DAYS)
            sample_idx = snap.indices
            if snap.dropped:
                warns.append(
                    f"spacecraft read: {len(snap.dropped)} requested time(s) "
                    "more than 1h from any fetched row were dropped"
                )
            if snap.collapsed:
                warns.append(
                    f"spacecraft read: {snap.collapsed} duplicate requested "
                    "time(s) collapsed onto an already-selected row"
                )
        sampled = _take(base, sample_idx)
        if len(sample_idx) == 0:
            dropped_count = len(snap.dropped) if req is not None else 0
            raise EngineError(
                f"spacecraft read: {dropped_count} requested time(s) all fell "
                "more than 1h from every fetched row -- nothing left to read "
                f"(axis spans {iso_from_mjd(float(axis[0]))} .. "
                f"{iso_from_mjd(float(axis[-1]))})"
            )

        sampled_axis = sampled.time.value
        if time_mode == "all":
            result = sampled
        elif time_mode == "window":
            lo = mjd_from_iso(t_start) if t_start else None
            hi = mjd_from_iso(t_end) if t_end else None
            mask = stacktime.window_mask(sampled_axis, lo, hi)
            if not mask.any():
                raise EngineError(
                    f"spacecraft read: window [{t_start!r}, {t_end!r}] selects "
                    f"no points (axis spans {iso_from_mjd(float(sampled_axis[0]))} "
                    f".. {iso_from_mjd(float(sampled_axis[-1]))})"
                )
            result = _take(sampled, np.nonzero(mask)[0])
        else:  # 'instant'
            if not time:
                raise EngineError("spacecraft read: time_mode='instant' requires 'time'")
            target = mjd_from_iso(time)
            picked = stacktime.instant(sampled, target, mode="nearest")
            actual = float(picked.time.value[0])
            if abs(actual - target) > SNAP_TOLERANCE_DAYS:
                raise EngineError(
                    f"spacecraft read: {time!r} is more than 1h from the axis "
                    f"(spans {iso_from_mjd(float(sampled_axis[0]))} .. "
                    f"{iso_from_mjd(float(sampled_axis[-1]))})"
                )
            result = picked

        self._last_warnings = tuple(warns)

        if component is None:
            keep = set(quantities)
        elif component == "ephemeris":
            keep = set()
        else:
            keep = {component}
        values = {name: result.values[name] for name in CANONICAL_QUANTITIES if name in keep}
        return StackDataset(r=result.r, t=result.t, p=result.p, values=values, time=result.time)

    def _fetch(
        self,
        routine_name: str,
        t0: str | None,
        t1: str | None,
        selected: tuple[str, ...],
        cache: bool,
        *,
        memoize: bool = True,
    ) -> StackDataset:
        """The shared fetch body for both a direct ``call('ephemeris' |
        'data', ...)`` and ``'read'`` (:meth:`_call_read`): cache read ->
        fetch under ``catch_warnings`` -> :meth:`_as_stack` -> cache
        write.

        ``memoize`` additionally consults/populates a per-engine,
        per-pass :attr:`_memo` (keyed like the cache path) so several
        Spacecraft Read nodes sharing one window/quantities selection
        fetch once, ``cache`` notwithstanding -- ``_call_read`` is the
        only caller that passes ``memoize=True`` (the default); a direct
        ``call('ephemeris' | 'data', ...)`` passes ``memoize=False`` so
        its own independent cache-only semantics are unaffected (a live
        ``cache=False`` refetch must stay a real refetch there).
        """
        key = (routine_name, t0, t1, selected)
        if memoize:
            memoized = self._memo.get(key)
            if memoized is not None:
                stack, warns = memoized
                self._last_warnings = warns
                return stack

        cache_path = self._cache_path(routine_name, t0, t1, selected)
        if cache:
            cached = self._cache_read(cache_path)
            if cached is not None:
                self._last_warnings = ()
                if memoize:
                    self._memo[key] = (cached, ())
                return cached

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                if routine_name == "ephemeris":
                    table = fetch_clean_spacecraft_ephemeris(self._sc, t0, t1)
                else:
                    table = fetch_clean_spacecraft_data(self._sc, t0, t1, set(selected))
            except EngineError:
                raise
            except Exception as exc:  # noqa: BLE001 -- engine boundary
                raise EngineError(f"{routine_name} failed: {exc}") from exc
        # Keep only cohoweb's own clamp/swap warnings -- astropy and
        # hapiclient issue their own (e.g. deprecation) warnings during
        # a fetch, and _clamp_window's stacklevel=3 makes filtering by
        # file/module unreliable (CohowebWarning docstring).
        self._last_warnings = tuple(
            str(w.message) for w in caught if issubclass(w.category, CohowebWarning)
        )

        stack = self._as_stack(table, selected)
        if cache:
            self._cache_write(cache_path, stack)
        if memoize:
            self._memo[key] = (stack, self._last_warnings)
        return stack

    def window(self) -> tuple[str | None, str | None]:
        """This engine's own time coverage, ISO strings (no I/O): the
        Spacecraft generator's own :attr:`spec` window when it resolves to
        two concrete bounds, else the spacecraft's raw Horizons
        availability window (:data:`~_pva.vendor.cohoweb.SCKEYS`), else
        ``(None, None)`` for a body with neither (e.g. a planet) -- the
        Spacecraft Read materializer's own ``refresh_domains`` derives its
        ``time``/``t_start``/``t_end`` defaults from this."""
        if self._spec is not None:
            t0, t1 = self._spec.window()
            if t0 is not None and t1 is not None:
                return t0, t1
        keys = SCKEYS[self._sc]
        if keys.jplt0 is not None and keys.jplt1 is not None:
            return (
                keys.jplt0.strftime(INPUT_DATE_FORMAT),
                keys.jplt1.strftime(INPUT_DATE_FORMAT),
            )
        return None, None

    # -- description ---------------------------------------------------

    def summary(self) -> PayloadSummary | None:
        """One component dot per configured quantity plus an
        ``'ephemeris'`` dot (SCHEMA, Generators > Spacecraft); no I/O.
        ``None`` before :meth:`build` (nothing resolved yet)."""
        if not self._built:
            return None
        sampling = self._spec.sampling if self._spec is not None else "all"
        components = (
            ComponentSummary(
                "ephemeris",
                role="series",
                shape=(),
                dtype="float64",
                unit="R_sun, rad, rad",
                caption="r, t, p + time",
            ),
            *(
                ComponentSummary(
                    q,
                    role="series",
                    shape=(),
                    dtype="float64",
                    unit=str(PHYS_UNITS[q]),
                    caption=q,
                )
                for q in self._quantities
            ),
        )
        return PayloadSummary(
            kind="spacecraft",
            caption=(
                f"{self._sc} · {sampling} · {len(self._quantities)} quantities"
            ),
            components=components,
        )

    # -- validation --------------------------------------------------------

    def _check_keys(self, routine_name: str) -> None:
        """The archive keys the routine needs must exist for this
        spacecraft."""
        keys = SCKEYS[self._sc]
        if routine_name == "data" and keys.hapi is None:
            raise EngineError(
                f"{self._sc!r} has no in-situ archive (HAPI key); the "
                f"data routine serves {sorted(SPACECRAFT_CHOICES)}"
            )
        if routine_name == "ephemeris" and keys.jpl is None:
            raise EngineError(
                f"{self._sc!r} has no JPL Horizons id — its trajectory "
                "is fetched together with its measurements by the "
                "'data' routine"
            )

    def _selected_quantities(
        self, routine_name: str, quantities: Any
    ) -> tuple[str, ...]:
        """The data routine's quantities in canonical order (blank
        means all); the ephemeris routine selects nothing."""
        if routine_name != "data":
            return ()
        if not quantities:
            return CANONICAL_QUANTITIES
        requested = {str(q) for q in quantities}
        unknown = requested - QUANTITY_CHOICES
        if unknown:
            raise EngineError(
                f"unknown quantities {sorted(unknown)}; expected a "
                f"subset of {sorted(QUANTITY_CHOICES)}"
            )
        return tuple(q for q in CANONICAL_QUANTITIES if q in requested)

    # -- payload assembly --------------------------------------------------

    def _as_stack(self, table: Any, selected: tuple[str, ...]) -> StackDataset:
        """A fetched ``QTable`` as a StackDataset.

        Points come from ``pos_r/t/p``; values are the selected
        quantities (canonical order); ``time`` (MJD, days) attaches as
        the stack's time **scale** (not a value array).
        ``table["time"]`` is assumed to be an astropy ``Time`` column
        (true of both vendor entry points, :func:`~_pva.vendor.cohoweb.
        fetch_clean_spacecraft_ephemeris` and :func:`~_pva.vendor.
        cohoweb.fetch_clean_spacecraft_data`).

        The whole table is stable-sorted by time and any exact
        duplicate stamp surviving that sort is dropped, recorded as a
        warning on :attr:`last_warnings` -- a raw archive fetch has
        been observed to repeat a row verbatim, which would otherwise
        violate the strictly-increasing time-scale invariant. Shape
        validation (mismatched point/value lengths) happens first,
        against the raw (unsorted) fetch, so a malformed table still
        fails with the same EngineError regardless of its time column.
        """
        values: dict[str, u.Quantity] = {}
        for name in selected:
            if name in table.colnames:
                values[name] = u.Quantity(table[name])
        try:
            stack = StackDataset(
                r=u.Quantity(table["pos_r"]).to(u.R_sun),
                t=u.Quantity(table["pos_t"]).to(u.rad),
                p=u.Quantity(table["pos_p"]).to(u.rad),
                values=values,
            )
        except (PvaError, u.UnitConversionError) as exc:
            # Widened from UnitConversionError alone -- a
            # StackDataset shape-validation failure (ValidationError,
            # a PvaError) must also become an EngineError at this
            # boundary, not escape as-is (abc.py Engine contract).
            raise EngineError(f"fetched trajectory failed validation: {exc}") from exc

        mjd = np.asarray(table["time"].mjd, dtype=float)
        order = np.argsort(mjd, kind="stable")
        sorted_mjd = mjd[order]
        keep = np.ones(sorted_mjd.shape, dtype=bool)
        if sorted_mjd.size > 1:
            keep[1:] = np.diff(sorted_mjd) != 0
        n_dropped = int(np.count_nonzero(~keep))
        order = order[keep]
        if n_dropped:
            self._last_warnings = (
                *self._last_warnings,
                f"spacecraft: dropped {n_dropped} duplicate time stamp(s)",
            )
        return StackDataset(
            r=stack.r[order],
            t=stack.t[order],
            p=stack.p[order],
            values={name: v[order] for name, v in stack.values.items()},
            time=u.Quantity(mjd[order], u.day),
        )

    # -- the fetch cache ---------------------------------------------------

    def _cache_path(
        self, routine_name: str, t0: Any, t1: Any, selected: tuple[str, ...]
    ) -> Path:
        # A "v2|" token so an old cache file (no ``time`` scale key)
        # misses under the current digest instead of loading with a
        # missing/misinterpreted key.
        key = "v2|" + "|".join(
            (self._sc, routine_name, str(t0), str(t1), ",".join(selected))
        )
        digest = hashlib.sha1(key.encode()).hexdigest()
        return self._cache_dir / f"{self._sc}_{routine_name}_{digest}.npz"

    def _cache_read(self, path: Path) -> StackDataset | None:
        """The cached stack, or None on a miss (or an unreadable
        file — the cache is advisory, never an error source).  A
        persistent read failure (e.g. a permissions error) is warned
        once per engine, not on every call.  A cache file
        written with no time scale (shouldn't happen, but guarded)
        restores with ``time=None``."""
        if not path.is_file():
            return None
        try:
            with np.load(path) as z:
                names = [str(n) for n in z["names"]]
                time = (
                    u.Quantity(z["time"], str(z["time_unit"]))
                    if "time" in z
                    else None
                )
                return StackDataset(
                    r=u.Quantity(z["r"], str(z["r_unit"])),
                    t=u.Quantity(z["t"], str(z["t_unit"])),
                    p=u.Quantity(z["p"], str(z["p_unit"])),
                    values={
                        name: u.Quantity(z[f"vs_{name}"], str(z[f"vs_{name}_unit"]))
                        for name in names
                    },
                    time=time,
                )
        except Exception as exc:  # noqa: BLE001 -- treat a bad file as a miss
            if not self._cache_read_failed:
                self._cache_read_failed = True
                warnings.warn(
                    f"spacecraft fetch cache at {self._cache_dir} could "
                    f"not be read ({exc}); refetching until it clears",
                    stacklevel=2,
                )
            return None

    def _cache_write(self, path: Path, stack: StackDataset) -> None:
        """Write the fetch cache atomically: a same-directory temp file
        plus ``os.replace``, so a crash or a concurrent read never
        observes a partially-written ``.npz``.  If the write itself
        fails (e.g. ``np.savez`` raises), the ``finally`` clears the
        stray temp file instead of leaving it behind; a successful
        write has already moved it to *path* by then, so the cleanup
        is a no-op on the happy path."""
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {
            "r": stack.r.value,
            "t": stack.t.value,
            "p": stack.p.value,
            "r_unit": str(stack.r.unit),
            "t_unit": str(stack.t.unit),
            "p_unit": str(stack.p.unit),
            "names": np.array(list(stack.values.keys())),
        }
        for name, q in stack.values.items():
            arrays[f"vs_{name}"] = q.value
            arrays[f"vs_{name}_unit"] = str(q.unit)
        if stack.time is not None:
            arrays["time"] = stack.time.value
            arrays["time_unit"] = str(stack.time.unit)
        tmp = path.with_suffix(".tmp")
        try:
            with open(tmp, "wb") as fh:
                np.savez(fh, **arrays)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
