"""Sequence -> time axis for directory-backed readers (SCHEMA,
"directory sets").

A directory-set reader (``base/nodes/readers.py``'s directory group)
carries a fixed ``t0``/``sequence_scale``/``dt``/``ratio``/``deltas``/
``table_path`` param surface (:class:`TimeSpec`) that maps each on-disk
sequence number to a point in time -- four formulas, selected by
``sequence_scale``:

- ``'linear'`` -- ``k · dt``.
- ``'geometric'`` -- ``dt · (ratio**k - 1) / (ratio - 1)``
  (``ratio == 1`` degenerates to linear).
- ``'explicit'`` -- ``sum(deltas[:k])``, one hand-entered
  ``deltas`` entry per step past the first on-disk sequence.
- ``'table'`` -- ``elapsed(seq) * MAS_TIME``, elapsed times read
  from a MAS dump-listing text file (:func:`parse_dump_listing`),
  keyed by *absolute* sequence number (not ``k``).

Each formula defines the *elapsed* time of a sequence.  In every
formula but ``'table'``, ``k = seq - sequences[0]`` (the first on-disk
sequence anchors the axis); the result is always converted to plain
days (``to_unit(..., u.day).value``).  ``t0`` is optional: when set,
the axis is anchored at that epoch (``mjd = t0_mjd + elapsed``); when
blank, the axis carries elapsed time only and is never shown as a
date.  :func:`from_spec` resolves one :class:`TimeSpec`
against a fileset's actual on-disk ``sequences`` into a concrete
:class:`TimeAxis` -- a strictly increasing ``(sequences, mjd)`` pair
supporting nearest/neighbor lookup, :meth:`TimeAxis.snap_sequence` for
the ``time_index`` sequence number, and :func:`select_sequence`, the
reader's one-sequence-per-evaluation rule (by sequence, by date, or
by elapsed time).

Pure and Qt-free; every failure raises
`~_pva.base.errors.ValidationError` naming the offending sequence(s)
or count.
"""

from __future__ import annotations

import bisect
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from astropy import units as u

from .errors import ValidationError
from .primitives import TimeStamp, iso_from_mjd, mjd_from_iso
from .quantity import MAS_TIME, to_unit

if TYPE_CHECKING:
    from .params import Parameter, ParameterSet

__all__ = [
    "TimeSpec",
    "TimeAxis",
    "TimeStepNote",
    "parse_dump_listing",
    "from_spec",
    "set_time_param_domains",
    "step_note",
    "select_sequence",
    "SampleSpec",
    "SnapResult",
    "snap_nearest",
    "SNAP_TOLERANCE_DAYS",
]

#: One hour, in MJD days -- the ``geomspace`` sampling formula's seed
#: step (module docstring: ``t0 + geomspace(1h, t1 - t0, n - 1)``).  Kept
#: distinct from :data:`SNAP_TOLERANCE_DAYS` (below): the two happen to
#: share a value today, but one is a sampling *formula* input and the
#: other a *snap tolerance* -- decoupled so a future change to either
#: doesn't silently move the other.
_HOUR_DAYS: float = 1.0 / 24.0

#: The Spacecraft generator's row-selection snap tolerance: one hour,
#: in MJD days -- a requested time farther than this from every
#: fetched hourly row is dropped rather than silently snapped to a
#: misleading neighbor.  Its own literal (not an alias of
#: :data:`_HOUR_DAYS`, even though the two happen to share a value today)
#: -- a future change to either constant must not silently move the other.
SNAP_TOLERANCE_DAYS: float = 1.0 / 24.0

#: :func:`snap_nearest`'s tie-break tolerance, in MJD days (~86
#: microseconds) -- comfortably above the float64 rounding noise a
#: linspace/geomspace-computed request can carry at an exact midpoint,
#: comfortably below any real-world time distinction.
_TIE_EPS_DAYS: float = 1e-9

#: One MAS dump-listing line: a (usually zero-padded) sequence number,
#: whitespace, a Fortran-style ``E`` float (elapsed FNORMT) -- Python's
#: own ``float()`` parses the ``E`` exponent marker unchanged (unlike
#: Fortran's ``D``), so the real listing's
#: ``0.6277894424023355E-002`` needs no special-casing.
_LISTING_LINE_RE = re.compile(r"^\s*(\d+)\s+(\S+)\s*$")


def parse_dump_listing(text: str) -> dict[int, float]:
    """Parse a MAS dump-listing's ``<sequence>  <elapsed>`` lines
    (table ``sequence_scale``); blank lines and ``#``-prefixed comments
    are skipped, as is any header text above the first data line -- a
    bare listing (``mas_dumps_3d.txt`` as MAS writes it) has none, and
    a column-title row is skipped rather than rejected.

    Returns
    -------
    dict of int to float
        Absolute on-disk sequence number -> elapsed time, in FNORMT
        (MAS code time) units.

    Raises
    ------
    ValidationError
        On a non-blank, non-comment line below the first data line
        that does not match ``<sequence> <elapsed>``, on a data line
        whose ``elapsed`` field does not parse as a float, or when no
        data line is found at all.
    """
    out: dict[int, float] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LISTING_LINE_RE.match(raw)
        if match is None:
            if not out:
                continue
            raise ValidationError(
                f"dump listing line {lineno}: expected '<sequence> "
                f"<elapsed>', got {raw!r}"
            )
        seq_text, elapsed_text = match.groups()
        try:
            elapsed = float(elapsed_text)
        except ValueError as exc:
            raise ValidationError(
                f"dump listing line {lineno}: not a number: {elapsed_text!r}"
            ) from exc
        out[int(seq_text)] = elapsed
    if not out:
        raise ValidationError(
            "dump listing: no '<sequence> <elapsed>' lines found"
        )
    return out


@dataclass(frozen=True)
class TimeSpec:
    """A reader directory group's time-axis parameters, gathered pure
    (module docstring).

    Parameters
    ----------
    t0 : str or None
        The axis origin: a naive-UTC ISO string (``ParamKind.DATETIME``
        normalized form) -- the time of the first on-disk sequence.
        ``None`` or blank means no epoch: the axis then carries elapsed
        time only (:attr:`TimeAxis.absolute` is False).
    scale : {'linear', 'geometric', 'explicit', 'table'}
        Which formula maps a sequence number to elapsed time past
        ``t0`` (module docstring).
    dt : astropy.units.Quantity or None
        linear/geometric only: the per-step (or ratio-scaled) time
        delta; ``None`` (blank) behaves like zero.
    ratio : float
        geometric only: the per-step delta multiplier (``1.0``
        degenerates to linear).
    deltas : tuple of str
        explicit only: one :func:`astropy.units.Quantity`-parseable
        string per step past the first on-disk sequence -- a bare (unit-less)
        number adopts ``default_unit``.
    table_path : str
        table only: the MAS dump-listing file path (parsed by the
        caller via :func:`parse_dump_listing` and handed to
        :func:`from_spec` as ``table``, not read again here).
    default_unit : astropy.units.UnitBase
        The unit a bare ``deltas`` entry adopts -- the reader's own
        class time unit (``FNORMT`` for MAS/POT3D, ``h`` otherwise).
    """

    t0: str | None
    scale: str
    dt: u.Quantity | None
    ratio: float
    deltas: tuple[str, ...]
    table_path: str
    default_unit: u.UnitBase = u.h


@dataclass(frozen=True)
class TimeAxis:
    """The resolved sequence -> time mapping for one fileset:
    ``sequences[i]`` (an on-disk sequence number) maps to ``mjd[i]``
    (its Modified Julian Date, UTC) -- ``mjd`` strictly increasing.

    Parameters
    ----------
    sequences : tuple of int
        The on-disk sequence numbers.
    mjd : tuple of float
        The Modified Julian Date of each sequence.
    elapsed : tuple of float, optional
        The per-sequence elapsed time in days (past the first on-disk
        sequence for the linear/geometric/explicit scales, the
        listing's absolute code time for table).  ``None`` derives it
        as ``mjd[i] - mjd[0]``.
    absolute : bool
        True when ``mjd`` is anchored at a real epoch.  When False,
        ``mjd`` equals ``elapsed`` (epoch MJD 0) and must never be
        shown as a date.

    Raises
    ------
    ValidationError
        If ``sequences``, ``mjd`` and ``elapsed`` differ in length, or
        ``mjd`` or ``elapsed`` is not strictly increasing.
    """

    sequences: tuple[int, ...]
    mjd: tuple[float, ...]
    elapsed: tuple[float, ...] | None = None
    absolute: bool = True

    def __post_init__(self) -> None:
        if len(self.sequences) != len(self.mjd):
            raise ValidationError(
                "TimeAxis: sequences and mjd must have the same length; "
                f"got {len(self.sequences)} and {len(self.mjd)}"
            )
        if len(self.mjd) == 0:
            raise ValidationError("TimeAxis: at least one sequence is required")
        if len(self.mjd) > 1 and not all(
            b > a for a, b in zip(self.mjd, self.mjd[1:])
        ):
            raise ValidationError("TimeAxis: mjd must be strictly increasing")
        if self.elapsed is None:
            first = self.mjd[0]
            object.__setattr__(
                self, "elapsed", tuple(value - first for value in self.mjd)
            )
        elif len(self.elapsed) != len(self.mjd):
            raise ValidationError(
                "TimeAxis: elapsed and mjd must have the same length; "
                f"got {len(self.elapsed)} and {len(self.mjd)}"
            )
        elif len(self.elapsed) > 1 and not all(
            b > a for a, b in zip(self.elapsed, self.elapsed[1:])
        ):
            raise ValidationError("TimeAxis: elapsed must be strictly increasing")

    @property
    def n(self) -> int:
        """The number of sequences on this axis."""
        return len(self.sequences)

    @staticmethod
    def _nearest_position(values: Sequence[float], x: float) -> int:
        """The position in the increasing ``values`` nearest ``x``
        (ties -> the lower one), clamped to the ends."""
        n = len(values)
        if n == 1:
            return 0
        pos = bisect.bisect_left(values, x)
        if pos <= 0:
            return 0
        if pos >= n:
            return n - 1
        before, after = values[pos - 1], values[pos]
        return pos - 1 if (x - before) <= (after - x) else pos

    def index_of(self, mjd: float) -> int:
        """The axis position (0-based, into :attr:`sequences`/
        :attr:`mjd`) nearest ``mjd``, clamped to ``[0, n - 1]``."""
        return self._nearest_position(self.mjd, mjd)

    def index_of_elapsed(self, days: float) -> int:
        """The axis position nearest the elapsed time ``days``
        (:attr:`elapsed`), clamped to ``[0, n - 1]``."""
        return self._nearest_position(self.elapsed, days)  # type: ignore[arg-type]

    def snap_sequence(self, seq: int) -> int:
        """The on-disk sequence number nearest ``seq`` (ties -> the
        lower one); ``seq`` itself when it is on disk.

        Raises
        ------
        ValueError
            If ``seq`` lies outside ``[sequences[0], sequences[-1]]``
            (the message names the range).
        """
        first, last = self.sequences[0], self.sequences[-1]
        if seq < first or seq > last:
            raise ValueError(f"sequence {seq} outside {first}..{last}")
        pos = bisect.bisect_left(self.sequences, seq)
        if self.sequences[pos] == seq:
            return seq
        before, after = self.sequences[pos - 1], self.sequences[pos]
        return before if (seq - before) <= (after - seq) else after

    def time_of(self, index: int) -> float:
        """The MJD at axis position ``index``."""
        return self.mjd[index]

    def stamp(self, index: int) -> TimeStamp:
        """The `~_pva.base.primitives.TimeStamp` at axis position
        ``index`` -- its ``.index`` is the *on-disk* sequence number
        (:attr:`sequences`\\ [index]), not the axis position."""
        return TimeStamp(index=self.sequences[index], mjd=self.mjd[index])

    def nearest(self, mjd: float) -> TimeStamp:
        """The `~_pva.base.primitives.TimeStamp` of the axis point
        nearest ``mjd`` (:meth:`index_of` then :meth:`stamp`)."""
        return self.stamp(self.index_of(mjd))

    def neighbors(self, mjd: float) -> tuple[int, int, float]:
        """The bracketing on-disk sequence numbers and interpolation
        weight for ``mjd``: ``(seq_lo, seq_hi, w)``, with
        ``w = (mjd - time_of(lo)) / (time_of(hi) - time_of(lo))``.

        Clamped to the axis ends (``seq_lo == seq_hi`` and ``w == 0``
        for ``mjd`` at or beyond either end); an exact hit on an
        interior knot also returns ``seq_lo == seq_hi`` and ``w == 0``.
        """
        if self.n == 1 or mjd <= self.mjd[0]:
            return self.sequences[0], self.sequences[0], 0.0
        if mjd >= self.mjd[-1]:
            return self.sequences[-1], self.sequences[-1], 0.0
        pos = bisect.bisect_left(self.mjd, mjd)
        if pos < self.n and self.mjd[pos] == mjd:
            return self.sequences[pos], self.sequences[pos], 0.0
        lo, hi = pos - 1, pos
        t_lo, t_hi = self.mjd[lo], self.mjd[hi]
        w = (mjd - t_lo) / (t_hi - t_lo)
        return self.sequences[lo], self.sequences[hi], float(w)


@dataclass(frozen=True)
class TimeStepNote:
    """Which on-disk file(s) a directory-set evaluation used.

    Parameters
    ----------
    files : tuple of str
        File basenames, one per quantity at the selected sequence.
    sequence : int
        The selected on-disk sequence number.
    iso : str or None
        The selected sequence's naive-UTC ISO time (``None`` on an axis
        with no epoch).
    elapsed : str, optional
        The selected sequence's elapsed time as display text, e.g.
        ``t = 12.5 FNORMT``.
    """

    files: tuple[str, ...]
    sequence: int
    iso: str | None
    elapsed: str | None = None

    def caption(self) -> str:
        """The full one-line description, e.g.
        ``br002045.h5, bt002045.h5 · seq 2045 · 2024-03-29T14:00``
        (the ISO time, then the elapsed time, whichever are present)."""
        parts = [f"{', '.join(self.files)}", f"seq {self.sequence}"]
        parts.extend(text for text in (self.iso, self.elapsed) if text)
        return " · ".join(parts)

    def short(self) -> str:
        """The compact tag for a node-card caption: ``#2045``."""
        return f"#{self.sequence}"


def _parse_delta(text: str, default_unit: u.UnitBase) -> u.Quantity:
    """One ``deltas`` entry: a bare (unit-less) number adopts
    ``default_unit``; anything else parses through
    :class:`astropy.units.Quantity`'s own string form (module
    docstring)."""
    stripped = text.strip()
    try:
        return u.Quantity(float(stripped), default_unit)
    except ValueError:
        pass
    try:
        return u.Quantity(stripped)
    except Exception as exc:  # noqa: BLE001 -- astropy raises assorted types
        raise ValidationError(
            f"deltas entry {text!r} is not a valid quantity"
        ) from exc


def from_spec(
    spec: TimeSpec,
    sequences: Sequence[int],
    *,
    table: Mapping[int, float] | None = None,
) -> TimeAxis:
    """Build the `TimeAxis` for one fileset's on-disk ``sequences``
    from a `TimeSpec` (module docstring formulas).

    Parameters
    ----------
    spec : TimeSpec
        The reader directory group's time-axis parameters.
    sequences : sequence of int
        The on-disk sequence numbers found by
        :func:`~_pva.base.engines.fileset.scan_directory`, strictly
        increasing; ``sequences[0]`` anchors ``spec.t0`` (``k = seq -
        sequences[0]`` in the linear/geometric/explicit formulas; table
        mode keys on the absolute sequence number instead).
    table : mapping of int to float, optional
        table scale only: ``{sequence: elapsed FNORMT}``, pre-parsed
        via :func:`parse_dump_listing`.

    Raises
    ------
    ValidationError
        On an unknown ``spec.scale``, too few ``deltas`` entries
        (explicit), or a fileset sequence missing from ``table``
        (table, naming up to 5 missing sequences).
    """
    first = sequences[0] if sequences else 0
    scale = spec.scale
    if scale == "linear":
        dt = spec.dt if spec.dt is not None else u.Quantity(0.0, spec.default_unit)
        elapsed = tuple(
            float(to_unit((seq - first) * dt, u.day).value) for seq in sequences
        )
    elif scale == "geometric":
        dt = spec.dt if spec.dt is not None else u.Quantity(0.0, spec.default_unit)
        ratio = spec.ratio
        values = []
        for seq in sequences:
            k = seq - first
            span = dt * k if ratio == 1.0 else dt * (ratio**k - 1) / (ratio - 1)
            values.append(float(to_unit(span, u.day).value))
        elapsed = tuple(values)
    elif scale == "explicit":
        parsed = [_parse_delta(text, spec.default_unit) for text in spec.deltas]
        max_k = max((seq - first for seq in sequences), default=0)
        if max_k > len(parsed):
            raise ValidationError(
                f"explicit sequence_scale requires {max_k} deltas past "
                f"the first sequence; got {len(parsed)}"
            )
        cumulative = [u.Quantity(0.0, spec.default_unit)]
        running = u.Quantity(0.0, spec.default_unit)
        for delta in parsed:
            running = running + delta
            cumulative.append(running)
        elapsed = tuple(
            float(to_unit(cumulative[seq - first], u.day).value) for seq in sequences
        )
    elif scale == "table":
        listing = table or {}
        missing = [seq for seq in sequences if seq not in listing]
        if missing:
            shown = missing[:5]
            more = "…" if len(missing) > 5 else ""
            raise ValidationError(
                f"table sequence_scale: no listing row for sequence(s) "
                f"{shown}{more}"
            )
        elapsed = tuple(
            float(to_unit(listing[seq] * MAS_TIME, u.day).value) for seq in sequences
        )
    else:
        raise ValidationError(f"unknown sequence_scale {scale!r}")
    if spec.t0:
        t0_mjd = mjd_from_iso(spec.t0)
        return TimeAxis(
            tuple(sequences),
            tuple(t0_mjd + value for value in elapsed),
            elapsed,
            True,
        )
    return TimeAxis(tuple(sequences), elapsed, elapsed, False)


def _time_value_unit(param: Parameter) -> str:
    """The current unit of the ``time_value`` row (its first declared
    choice while none is set)."""
    if param.unit:
        return param.unit
    return param.unit_choices[0]


def set_time_param_domains(params: ParameterSet, axis: TimeAxis) -> None:
    """Derive a node's step rows from a shared time axis:
    ``time_index`` is bounded to the first..last on-disk sequence
    (derived: the first); ``time`` to the first/last ISO timestamp
    (derived: the first) -- both cleared while the axis has no epoch;
    ``time_value`` (when the node carries it) to the first/last elapsed
    time in its current unit (derived: the first).  ``params`` is the
    node's parameter set."""
    index_param = params["time_index"]
    index_param.set_bounds(axis.sequences[0], axis.sequences[-1])
    index_param.set_derived(axis.sequences[0])
    time_param = params["time"]
    if axis.absolute:
        first_iso = iso_from_mjd(axis.mjd[0])
        last_iso = iso_from_mjd(axis.mjd[-1])
        time_param.set_bounds(first_iso, last_iso)
        time_param.set_derived(first_iso)
    else:
        time_param.set_bounds(None, None)
        time_param.set_derived(None)
    if "time_value" in params:
        value_param = params["time_value"]
        unit = _time_value_unit(value_param)
        first, last = (
            float(to_unit(u.Quantity(days, u.day), unit).value)
            for days in (axis.elapsed[0], axis.elapsed[-1])  # type: ignore[index]
        )
        value_param.set_bounds(first, last)
        value_param.set_derived(first)


def step_note(
    axis: TimeAxis,
    files: Sequence[str],
    sequence: int,
    *,
    unit: str | None = None,
) -> TimeStepNote:
    """The :class:`TimeStepNote` for ``sequence`` (an on-disk number on
    ``axis``) read from ``files``: the ISO time when the axis has an
    epoch, and the elapsed time as ``t = <value> <unit>`` (``unit`` an
    astropy unit string; ``None`` -> days) when it does not."""
    pos = axis.sequences.index(sequence)
    iso = iso_from_mjd(axis.mjd[pos]) if axis.absolute else None
    elapsed = None
    if not axis.absolute:
        target = unit or "d"
        days = u.Quantity(axis.elapsed[pos], u.day)  # type: ignore[index]
        value = float(to_unit(days, target).value)
        elapsed = f"t = {value:g} {target}"
    return TimeStepNote(
        files=tuple(files), sequence=sequence, iso=iso, elapsed=elapsed
    )


def select_sequence(
    axis: TimeAxis,
    *,
    mode: str,
    index: int | None,
    iso: str | None,
    elapsed: float | None = None,
) -> int:
    """The one on-disk sequence a directory-set reader selects.

    ``mode='index'``: a blank ``index`` selects the first on-disk
    sequence; otherwise ``index`` snaps to the nearest on-disk sequence
    (ties to the lower one).  ``mode='value'`` (By Date): the on-disk
    sequence nearest the ISO time ``iso``; needs an axis with an epoch.
    ``mode='elapsed'`` (By Time): the on-disk sequence nearest the
    elapsed time ``elapsed`` (days).

    Raises
    ------
    ValueError
        ``index`` outside the first..last on-disk sequence, a blank
        ``iso`` in value mode, a value mode on an axis with no epoch, or
        a blank ``elapsed`` in elapsed mode.
    """
    if mode == "value":
        if not axis.absolute:
            raise ValueError("t0 is blank — set t0 for By Date, or use By Time")
        if not iso:
            raise ValueError("time is blank and no derived default is available")
        return axis.nearest(mjd_from_iso(iso)).index
    if mode == "elapsed":
        if elapsed is None:
            raise ValueError(
                "time_value is blank and no derived default is available"
            )
        return axis.sequences[axis.index_of_elapsed(elapsed)]
    if index is None:
        return axis.sequences[0]
    try:
        return axis.snap_sequence(int(index))
    except ValueError:
        raise ValueError(
            f"time_index {int(index)} outside "
            f"{axis.sequences[0]}..{axis.sequences[-1]}"
        ) from None


# ---------------------------------------------------------------------------
# SampleSpec / snap_nearest (SCHEMA, Generators > Spacecraft)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SampleSpec:
    """The Spacecraft generator's row-selection spec (SCHEMA, Generators >
    Spacecraft: a time definition **selects** which already-fetched
    hourly rows survive -- it never resamples/interpolates a value).

    Parameters
    ----------
    t0, t1 : str or None
        The fetch window (naive-UTC ISO strings, or ``None``) -- blank for
        ``'explicit'`` (:meth:`window` computes it instead from
        :attr:`times`).
    sampling : {'all', 'linspace', 'geomspace', 'explicit'}
        - ``'all'`` -- keep every fetched hourly row in ``[t0, t1]``.
        - ``'linspace'`` -- ``n`` times, evenly spaced across the
          *effective* fetched window, each snapped to its nearest row.
        - ``'geomspace'`` -- ``t0`` then ``t0 + geomspace(1h, t1 - t0,
          n - 1)``, each snapped to its nearest row.
        - ``'explicit'`` -- :attr:`times`, each snapped to its nearest row.
    n : int or None
        ``linspace``/``geomspace`` only: the point count (``>= 2``).
    times : tuple of str
        ``explicit`` only: the requested ISO-8601 times (raw, hand-typed
        -- not yet validated by :class:`~_pva.base.params.Parameter`, so
        this class validates each entry itself).

    Raises
    ------
    ValidationError
        On an unknown ``sampling``, a missing/too-small ``n`` for
        ``linspace``/``geomspace``, an empty ``times`` for ``explicit``,
        or a ``times`` entry that is not a valid ISO-8601 datetime
        (naming the offending entry).
    """

    t0: str | None
    t1: str | None
    sampling: str
    n: int | None = None
    times: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.sampling not in ("all", "linspace", "geomspace", "explicit"):
            raise ValidationError(f"SampleSpec: unknown sampling {self.sampling!r}")
        if self.sampling in ("linspace", "geomspace") and (
            self.n is None or self.n < 2
        ):
            raise ValidationError(
                f"SampleSpec: sampling={self.sampling!r} requires n >= 2; "
                f"got {self.n!r}"
            )
        if self.sampling == "explicit":
            if not self.times:
                raise ValidationError(
                    "SampleSpec: sampling='explicit' requires at least one time"
                )
            for entry in self.times:
                try:
                    mjd_from_iso(entry)
                except ValueError as exc:
                    raise ValidationError(
                        f"SampleSpec: not a valid ISO-8601 time {entry!r}"
                    ) from exc

    def window(self) -> tuple[str | None, str | None]:
        """The fetch window this spec needs: :attr:`t0`/:attr:`t1`
        verbatim, or (``'explicit'``) the floor/ceil-hour ISO of
        :attr:`times`'s min/max -- wide enough that every requested time
        falls within a fetched hourly row's reach."""
        if self.sampling != "explicit":
            return self.t0, self.t1
        mjds = [mjd_from_iso(t) for t in self.times]
        lo = math.floor(min(mjds) * 24.0) / 24.0
        hi = math.ceil(max(mjds) * 24.0) / 24.0
        return iso_from_mjd(lo), iso_from_mjd(hi)

    def requested_mjd(self, lo_mjd: float, hi_mjd: float) -> np.ndarray | None:
        """The requested sample points (MJD, days) over the *effective*
        fetched window ``[lo_mjd, hi_mjd]`` -- ``None`` for ``'all'``
        (every fetched row survives, nothing to snap)."""
        if self.sampling == "all":
            return None
        if self.sampling == "linspace":
            return np.linspace(lo_mjd, hi_mjd, int(self.n))
        if self.sampling == "geomspace":
            span = hi_mjd - lo_mjd
            offsets = np.geomspace(_HOUR_DAYS, span, int(self.n) - 1)
            return np.concatenate(([lo_mjd], lo_mjd + offsets))
        # 'explicit'
        return np.array([mjd_from_iso(t) for t in self.times], dtype=float)


@dataclass(frozen=True)
class SnapResult:
    """One :func:`snap_nearest` outcome.

    Parameters
    ----------
    indices : ndarray of int
        The unique, sorted axis indices the requested times snapped to.
    dropped : tuple of float
        The requested MJDs farther than ``tol`` from every axis row (never
        snapped to anything).
    collapsed : int
        The number of requested times that snapped to an axis index another
        requested time already claimed (duplicates collapsed away).
    """

    indices: np.ndarray
    dropped: tuple[float, ...]
    collapsed: int


def snap_nearest(
    axis_mjd: np.ndarray, requested_mjd: np.ndarray, *, tol: float = SNAP_TOLERANCE_DAYS
) -> SnapResult:
    """Snap each of ``requested_mjd`` to its nearest ``axis_mjd`` row
    (``argmin |Δt|``, ties -> the earlier row -- the same convention as
    :meth:`TimeAxis.index_of`), dropping any farther than ``tol`` and
    collapsing duplicate hits (see the module docstring)."""
    axis = np.asarray(axis_mjd, dtype=float)
    n = len(axis)
    kept: list[int] = []
    dropped: list[float] = []
    for r in np.atleast_1d(np.asarray(requested_mjd, dtype=float)):
        pos = bisect.bisect_left(axis, r)
        if pos <= 0:
            idx = 0
        elif pos >= n:
            idx = n - 1
        else:
            before, after = axis[pos - 1], axis[pos]
            d_before, d_after = r - before, after - r
            # A genuine tie (e.g. a linspace point sitting exactly midway
            # between two hourly rows) must resolve to the earlier row
            # regardless of sub-microsecond float noise in how `r` itself
            # was computed (`requested_mjd`'s linspace/geomspace formulas)
            # -- a bare `<=` would let that noise pick either side.
            idx = pos - 1 if d_before <= d_after + _TIE_EPS_DAYS else pos
        if abs(axis[idx] - r) > tol:
            dropped.append(float(r))
            continue
        kept.append(int(idx))
    unique_sorted = sorted(set(kept))
    collapsed = len(kept) - len(unique_sorted)
    return SnapResult(
        indices=np.array(unique_sorted, dtype=int),
        dropped=tuple(dropped),
        collapsed=collapsed,
    )
