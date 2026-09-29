"""The Table engine: reading a flat point table (CSV / DAT / HDF 1-D
datasets) into a :class:`~_pva.base.dataset.StackDataset`.

SCHEMA (Generators > Reader): a Table reader is a ``generator(reader)``
handle whose ``subtype = "reader"`` lets it flow into the same Read
node as the HDF-backed readers (R6) -- with one restriction: a table
carries no natural windowing (no grid, no rank), so :meth:`ReadNode.
evaluate` accepts ``method='all'`` only for a Table generator, raising
otherwise.

Column tables (R7): CSV / DAT are read via
:func:`astropy.table.Table.read`; ``table_format`` picks the ascii
parser -- ``basic``/``csv``/``fixed_width`` pin ``ascii.basic``/
``ascii.csv``/``ascii.fixed_width`` outright, while ``auto`` peeks the
file's first non-blank line: one starting with ``'|'`` reads as
``ascii.fixed_width`` (astropy's own ``format="ascii"`` guess never
selects fixed width), anything else is handed to that guess. HDF is
read via ``h5py``, one 1-D dataset per column.  No pandas dependency.

A table's three "coordinate" columns are interpreted per ``frame``:
``'rtp'`` -- the columns are already physical ``(r, t, p)`` in
``R_sun`` / ``rad`` / ``rad``; ``'xyz'`` -- Cartesian, converted via
:func:`~_pva.base.geometry.xyz_to_rtp`.  Every other selected column
becomes a named value array (``values``); an optional ``time`` column
attaches as the stack's time **scale** (not a value array).  A
string-dtype ``time`` column is parsed as an ISO timestamp (``T`` or
space separator -- the first space of each entry normalizes to ``T``
before parsing, so a column may mix both separators -- any fractional
precision) via `astropy.time.Time`, ignoring ``time_unit``/``t0``
(they apply to numeric time columns only); a numeric ``time`` column
is instead read through ``time_unit`` (the column's own unit --
day/hour/minute/second) and ``t0``: blank takes the column as
already-absolute MJD (in ``time_unit``), set takes it as elapsed time
past that origin.
"""

from __future__ import annotations

import os
from typing import Any, ClassVar

import astropy.units as u
import numpy as np

from ..dataset import StackDataset
from ..errors import EngineError
from ..geometry import xyz_to_rtp
from ..primitives import FileRef, mjd_from_iso
from ..quantity import to_unit
from ..registries import register_engine
from .abc import Engine

__all__ = ["FORMATS", "FRAMES", "TABLE_FORMATS", "TIME_UNITS", "TableEngine"]

#: The three supported table file formats.
FORMATS: tuple[str, str, str] = ("csv", "dat", "hdf")

#: The two coordinate-column interpretations.
FRAMES: tuple[str, str] = ("rtp", "xyz")

#: The ``table_format`` CHOICE domain -- how the ascii (CSV/DAT) reader
#: parses rows; ``'basic'``/``'csv'``/``'fixed_width'`` pin one astropy
#: ascii reader outright, ``'auto'`` peeks the file's first non-blank
#: line (a ``'|'``-led line reads as ``ascii.fixed_width``, astropy's
#: own guess never selects it; anything else goes to astropy's
#: ``format="ascii"`` guess).  Ignored for the ``'hdf'`` file format.
TABLE_FORMATS: tuple[str, str, str, str] = ("auto", "basic", "csv", "fixed_width")

#: ``table_format`` -> the astropy ascii reader format string.
_ASCII_READERS: dict[str, str] = {
    "auto": "ascii",
    "basic": "ascii.basic",
    "csv": "ascii.csv",
    "fixed_width": "ascii.fixed_width",
}

#: The ``time_unit`` CHOICE domain -- day / hour / minute /
#: second, all valid `astropy.units.Unit` strings.
TIME_UNITS: tuple[str, str, str, str] = ("d", "h", "min", "s")


@register_engine("table")
class TableEngine(Engine):
    """A lazy reader over one flat point table.

    Parameters
    ----------
    file : FileRef or path-like
        The table file this engine wraps.  Identity is the path.
    format : {'csv', 'dat', 'hdf'}
        The file format (R7).
    table_format : {'auto', 'basic', 'csv', 'fixed_width'}, optional
        CSV / DAT only: which astropy ascii reader parses the file;
        ``'auto'`` reads a table whose first non-blank line starts
        with ``'|'`` as fixed width and otherwise lets astropy guess
        (which never selects fixed width; class docstring).  Ignored
        for ``format='hdf'``.  Default ``'auto'``.
    frame : {'rtp', 'xyz'}, optional
        How the three coordinate columns (``coords``) are interpreted.
        Default ``'rtp'``.
    coords : sequence of (str or None), optional
        The three coordinate column names, in ``frame`` order
        (``(r, t, p)`` or ``(x, y, z)``); a ``None`` entry is not yet
        configured. Default ``(None, None, None)``.
    values : sequence of str, optional
        Column names attached as named value arrays.  Default ``()``.
    time : str, optional
        A column attached as the stack's time scale (not a value
        array).  A string-dtype column is parsed as an ISO timestamp
        (class docstring); ``time_unit``/``t0`` apply only to a
        numeric column.  Default ``None``.
    time_unit : {'d', 'h', 'min', 's'}, optional
        A numeric ``time`` column's own unit; ignored for an ISO
        column.  Default ``'d'``.
    t0 : str, optional
        A naive-UTC ISO string origin for a numeric ``time`` column
        (ignored for an ISO column): blank (default) takes the column
        as already-absolute MJD (in ``time_unit``); set, the column is
        elapsed time past ``t0``.  Default ``None``.
    header : bool, optional
        CSV / DAT only: whether the file's first row is a header
        (``False`` synthesizes ``c0 .. cN`` column names).  Default
        True.
    unit : str, optional
        Attached to every ``values`` array (blank means
        dimensionless).  Default ``None``.

    Raises
    ------
    EngineError
        On an unknown ``format``, ``table_format``, ``frame``, or
        ``time_unit``.
    """

    __slots__ = (
        "_file",
        "_format",
        "_table_format",
        "_frame",
        "_coords",
        "_values",
        "_time",
        "_time_unit",
        "_t0",
        "_header",
        "_unit",
        "_columns",
        "_table",
    )

    subtype: ClassVar[str] = "reader"

    def __init__(
        self,
        file: FileRef | os.PathLike[str] | str,
        *,
        format: str,
        table_format: str = "auto",
        frame: str = "rtp",
        coords: tuple[str | None, str | None, str | None] = (None, None, None),
        values: tuple[str, ...] = (),
        time: str | None = None,
        time_unit: str = "d",
        t0: str | None = None,
        header: bool = True,
        unit: str | None = None,
    ) -> None:
        super().__init__()
        if format not in FORMATS:
            raise EngineError(f"unknown table format {format!r}; expected one of {FORMATS}")
        if table_format not in TABLE_FORMATS:
            raise EngineError(
                f"unknown table_format {table_format!r}; expected one of {TABLE_FORMATS}"
            )
        if frame not in FRAMES:
            raise EngineError(f"unknown table frame {frame!r}; expected one of {FRAMES}")
        if time_unit not in TIME_UNITS:
            raise EngineError(
                f"unknown table time_unit {time_unit!r}; expected one of {TIME_UNITS}"
            )
        self._file = file if isinstance(file, FileRef) else FileRef(file)
        self._format = format
        self._table_format = table_format
        self._frame = frame
        self._coords = tuple(coords)
        self._values = tuple(values)
        self._time = time or None
        self._time_unit = time_unit
        self._t0 = t0 or None
        self._header = bool(header)
        self._unit = unit or None
        self._columns: tuple[str, ...] | None = None
        self._table: Any = None

    # -- identity ------------------------------------------------------------

    @property
    def file(self) -> FileRef:
        """The wrapped file reference."""
        return self._file

    @property
    def format(self) -> str:
        """The table file format."""
        return self._format

    @property
    def table_format(self) -> str:
        """The ascii reader ``table_format`` (CSV / DAT only)."""
        return self._table_format

    # -- lifecycle -------------------------------------------------------------

    def build(self) -> None:
        """Acquire the engine: validate the path and read the column
        names (a full read for CSV/DAT -- both are small, flat text
        files; a cheap dataset-name listing for HDF).

        Raises
        ------
        EngineError
            If the file does not exist or cannot be parsed.
        """
        if self._built:
            return
        if not self._file.exists:
            raise EngineError(f"table file not found: {self._file.path}")
        self._columns = self._read_columns()
        self._built = True

    def dispose(self) -> None:
        """Drop the cached table/column names.  Safe to call twice."""
        self._columns = None
        self._table = None
        self._built = False

    # -- metadata --------------------------------------------------------------

    def columns(self) -> tuple[str, ...]:
        """The table's column names, in file order."""
        if not self._built:
            self.build()
        assert self._columns is not None
        return self._columns

    # -- materialization ---------------------------------------------------

    def call(self, routine_name: str, **kwargs: Any) -> StackDataset:
        """Run one materialization.

        Parameters
        ----------
        routine_name : {'readall'}
            A table supports only the windowless full read (R6: the
            Read node accepts ``method='all'`` only for a table
            generator).

        Returns
        -------
        StackDataset
            The table's rows as points, ``r``/``t``/``p`` per
            :attr:`frame` (class docstring), plus one named value array
            per :attr:`values` entry and (when configured) a ``time``
            scale.

        Raises
        ------
        EngineError
            On an unknown routine/kwarg, an unconfigured coordinate
            column, a configured column absent from the file, a column
            with mismatched length, any underlying read failure, or a
            non-monotonic ``time`` column (naming it).
        """
        if routine_name != "readall":
            raise EngineError(
                f"table reader has no routine {routine_name!r}; only 'readall' "
                "is supported (a table carries no windowing)"
            )
        if kwargs:
            raise EngineError(
                f"table reader routine 'readall': unknown parameters {sorted(kwargs)}"
            )
        if not self._built:
            self.build()
        columns = self._read_full()
        c1, c2, c3 = self._coords
        for name in (c1, c2, c3):
            if not name:
                raise EngineError("table reader: coordinate columns are not configured")
        try:
            lengths = {len(columns[name]) for name in (c1, c2, c3, *self._values)}
            if self._time:
                lengths.add(len(columns[self._time]))
        except KeyError as exc:
            raise EngineError(
                f"table reader: configured column {exc.args[0]!r} not found in the file"
            ) from exc
        if len(lengths) > 1:
            raise EngineError(
                f"table reader: columns have mismatched lengths {sorted(lengths)}"
            )
        a1 = self._numeric_column(columns, c1)
        a2 = self._numeric_column(columns, c2)
        a3 = self._numeric_column(columns, c3)
        if self._frame == "xyz":
            r, t, p = xyz_to_rtp(np.stack((a1, a2, a3), axis=0))
        else:
            r, t, p = a1, a2, a3
        values: dict[str, u.Quantity] = {}
        unit = self._unit
        for name in self._values:
            arr = self._numeric_column(columns, name)
            values[name] = u.Quantity(arr, unit) if unit else u.Quantity(arr)
        time: u.Quantity | None = None
        if self._time:
            raw_time = np.asarray(columns[self._time])
            if raw_time.dtype.kind in ("U", "S", "O"):
                mjd = self._iso_time_to_mjd(raw_time)
            else:
                arr = self._numeric_column(columns, self._time)
                elapsed = to_unit(u.Quantity(arr, u.Unit(self._time_unit)), u.day).value
                mjd = mjd_from_iso(self._t0) + elapsed if self._t0 else elapsed
            if mjd.size > 1 and not np.all(np.diff(mjd) > 0):
                raise EngineError(
                    f"table reader: column {self._time!r} is not strictly "
                    "increasing; the time scale must be monotonic"
                )
            time = u.Quantity(mjd, u.day)
        return StackDataset(
            u.Quantity(r, u.R_sun),
            u.Quantity(t, u.rad),
            u.Quantity(p, u.rad),
            values,
            time=time,
        )

    # -- internals ---------------------------------------------------------

    def _read_columns(self) -> tuple[str, ...]:
        """The file's column names, without necessarily materializing
        every array (HDF: a cheap dataset-name listing; CSV/DAT: a
        full parse -- both formats are small flat tables)."""
        if self._format == "hdf":
            import h5py

            with h5py.File(self._file.path, "r") as f:
                return tuple(
                    name for name in f if isinstance(f[name], h5py.Dataset)
                )
        table = self._read_ascii_table()
        return tuple(table.colnames)

    def _numeric_column(self, columns: dict[str, np.ndarray], name: str) -> np.ndarray:
        """A configured column as ``float64``, or a clear EngineError
        naming ``name`` when it is not numeric (a coordinate or value
        column selection)."""
        try:
            return np.asarray(columns[name], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise EngineError(
                f"table reader: column {name!r} is not numeric; a "
                f"coordinate or value column must be numeric ({exc})"
            ) from exc

    def _iso_time_to_mjd(self, raw: np.ndarray) -> np.ndarray:
        """Parse a string ``time`` column of ISO timestamps (``T`` or
        space separator -- a column may mix both, since each entry's
        first space normalizes to ``T`` before parsing, any fractional
        precision) to MJD (UTC)."""
        from astropy.time import Time

        strings = [str(v).strip() for v in raw]
        if any(s == "" or s.lower() == "nan" for s in strings):
            raise EngineError(
                f"table reader: column {self._time!r} has blank entries; "
                "every row needs an ISO timestamp"
            )
        normalized = [s.replace(" ", "T", 1) for s in strings]
        try:
            times = Time(normalized, scale="utc")
        except Exception as exc:  # noqa: BLE001 -- engine boundary
            raise EngineError(
                f"table reader: column {self._time!r} could not be parsed "
                f"as ISO timestamps: {exc}"
            ) from exc
        return np.asarray(times.mjd, dtype=np.float64)

    def _resolve_ascii_reader_format(self) -> str:
        """The concrete astropy ascii reader for :attr:`table_format`:
        a pinned choice maps straight through :data:`_ASCII_READERS`;
        ``'auto'`` peeks the file's first non-blank line (class
        docstring) -- one starting with ``'|'`` reads as
        ``ascii.fixed_width`` (astropy's own guess never selects it),
        anything else is handed to that guess."""
        if self._table_format != "auto":
            return _ASCII_READERS[self._table_format]
        first_line = self._first_non_blank_line()
        if first_line is not None and first_line.startswith("|"):
            return "ascii.fixed_width"
        return "ascii"

    def _first_non_blank_line(self) -> str | None:
        """The file's first non-blank line, stripped -- ``None`` for
        an empty or unreadable file (the ``'auto'`` peek falls back to
        astropy's own guess in that case)."""
        try:
            with open(self._file.path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    stripped = line.strip()
                    if stripped:
                        return stripped
        except OSError:
            return None
        return None

    def _read_ascii_table(self) -> Any:
        """The cached :class:`astropy.table.Table` for CSV / DAT."""
        if self._table is None:
            from astropy.table import Table

            fmt = self._resolve_ascii_reader_format()
            try:
                if self._header:
                    table = Table.read(self._file.path, format=fmt)
                else:
                    delimiter = "," if fmt == "ascii.csv" else None
                    kwargs: dict[str, Any] = {"format": "ascii.no_header"}
                    if delimiter is not None:
                        kwargs["delimiter"] = delimiter
                    table = Table.read(self._file.path, **kwargs)
                    table.rename_columns(
                        table.colnames, [f"c{i}" for i in range(len(table.colnames))]
                    )
            except Exception as exc:  # noqa: BLE001 -- engine boundary
                raise EngineError(
                    f"table reader could not parse {self._file.path}: {exc}"
                ) from exc
            self._table = table
        return self._table

    def _read_full(self) -> dict[str, np.ndarray]:
        """Every column as a plain ndarray, keyed by name."""
        if self._format == "hdf":
            import h5py

            try:
                with h5py.File(self._file.path, "r") as f:
                    return {
                        name: np.asarray(f[name][...])
                        for name in f
                        if isinstance(f[name], h5py.Dataset)
                    }
            except Exception as exc:  # noqa: BLE001 -- engine boundary
                raise EngineError(
                    f"table reader could not read {self._file.path}: {exc}"
                ) from exc
        table = self._read_ascii_table()
        return {name: self._masked_to_plain(table[name]) for name in table.colnames}

    def _masked_to_plain(self, column: Any) -> np.ndarray:
        """A table column as a plain ndarray -- a masked entry (a
        short/ragged ascii row) fills to ``""`` (string columns) or
        ``nan`` (numeric), never astropy's raw masked fill buffer.

        An int/uint/bool column cannot hold ``nan`` in place (astropy
        raises), so it first casts to ``float64`` -- the same
        ``float64`` :meth:`_numeric_column` would coerce it to anyway
        once selected as a coordinate or value column; an unselected
        one simply reads through as float64 instead of its original
        dtype, never raising."""
        mask = getattr(column, "mask", None)
        if mask is None or not np.any(mask):
            return np.asarray(column)
        if column.dtype.kind in ("U", "S", "O"):
            return np.asarray(column.filled(""))
        if column.dtype.kind != "f":
            column = column.astype(np.float64)
        return np.asarray(column.filled(np.nan))

    def __repr__(self) -> str:
        return (
            f"<TableEngine format={self._format!r} file={self._file.path!r} "
            f"built={self._built}>"
        )
