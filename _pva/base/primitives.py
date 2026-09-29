"""Payload primitives: FileRef, Number, Array.

These are the value types carried by the ``primitive`` currency
(SCHEMA, "Graph Schema"): a file reference (path identity, nothing
read), a scalar Quantity, and a bare Quantity array with no mesh
semantics.  A boolean-dtype `Array` is just data — no separate mask
variant.

All numeric payloads keep their source dtype — no implicit downcasts
ever (SCHEMA, "Numeric conventions").
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from astropy import units as u
from astropy.time import Time

from ..utils.typing import PathLike
from .errors import ValidationError
from .quantity import as_quantity

__all__ = ["FileRef", "Number", "Array", "TimeStamp", "mjd_from_iso", "iso_from_mjd"]


@dataclass(frozen=True)
class FileRef:
    """A reference to a file by path.

    Identity **is** the path: two FileRefs compare and hash equal iff
    their path strings are equal. Nothing is read at construction —
    a FileRef is consumable only by a Generator, which owns all I/O.

    Parameters
    ----------
    path : str or os.PathLike
        The file path; normalized to ``str`` at construction.
    """

    path: PathLike

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", os.fspath(self.path))

    @property
    def exists(self) -> bool:
        """True iff the path currently exists on disk."""
        return os.path.exists(self.path)

    def __fspath__(self) -> str:
        """Support ``os.fspath(ref)`` / ``open(ref)``."""
        return str(self.path)

    @property
    def nbytes(self) -> int:
        """In-memory payload size (the path string only; nothing is read)."""
        return len(str(self.path).encode())


@dataclass(frozen=True, eq=False)
class Number:
    """A scalar `~astropy.units.Quantity` (value + unit).

    Parameters
    ----------
    quantity : Quantity or scalar
        The scalar to wrap; plain scalars become dimensionless.

    Raises
    ------
    ValidationError
        If the wrapped value is not a scalar (0-d).
    """

    quantity: u.Quantity

    def __post_init__(self) -> None:
        q = as_quantity(self.quantity)
        if q.ndim != 0:
            raise ValidationError(f"Number requires a scalar; got shape {q.shape}")
        object.__setattr__(self, "quantity", q)

    @property
    def value(self) -> float | int | bool:
        """The bare numeric value (unit stripped)."""
        return self.quantity.value

    @property
    def unit(self) -> u.UnitBase:
        """The attached unit."""
        return self.quantity.unit

    @property
    def nbytes(self) -> int:
        """Payload memory in bytes."""
        return int(self.quantity.nbytes)


def iso_from_mjd(mjd: float) -> str:
    """A naive-UTC ISO string (seconds precision) for a Modified Julian
    Date (UTC everywhere, module docstring / SCHEMA)."""
    return Time(mjd, format="mjd", scale="utc").datetime.isoformat(timespec="seconds")


def mjd_from_iso(iso: str) -> float:
    """The Modified Julian Date (UTC) for a naive-UTC ISO string (as
    :func:`~_pva.base.params.Parameter._validate` normalizes a DATETIME
    value)."""
    return float(Time(datetime.fromisoformat(iso), scale="utc").mjd)


@dataclass(frozen=True, eq=False)
class TimeStamp:
    """A single point on the sequence -> time axis (SCHEMA, directory
    sets / time): the DateTime controller's payload, and what a Read
    node's ``time`` drive port or ``time_interp`` neighbor lookup
    consumes.

    Parameters
    ----------
    index : int or None
        The originating on-disk sequence number, when this timestamp
        came from one exactly (a fileset's ``nearest`` neighbor); None
        for a value not tied to one (a hand-entered DateTime, or a
        ``linear``-interpolated in-between point).
    mjd : float
        The Modified Julian Date, UTC.

    Raises
    ------
    ValidationError
        If ``mjd`` is not finite.
    """

    index: int | None
    mjd: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.mjd):
            raise ValidationError(f"TimeStamp requires a finite mjd; got {self.mjd!r}")

    @property
    def time(self) -> Time:
        """The astropy ``Time``, UTC."""
        return Time(self.mjd, format="mjd", scale="utc")

    @property
    def iso(self) -> str:
        """A naive-UTC ISO string (seconds precision)."""
        return iso_from_mjd(self.mjd)

    @property
    def quantity(self) -> u.Quantity:
        """The MJD as a plain ``Quantity`` in days."""
        return u.Quantity(self.mjd, u.day)

    @property
    def nbytes(self) -> int:
        """Payload memory in bytes (one ``int`` index + one ``float64``
        mjd, whether or not ``index`` is set)."""
        return 16


@dataclass(frozen=True, eq=False)
class Array:
    """A bare Quantity ndarray — no mesh semantics.

    The source dtype is always kept: wrapping never changes int,
    float32, or bool arrays — a boolean-dtype array is just data.

    Parameters
    ----------
    quantity : Quantity or array-like
        The array to wrap (at least 1-D); plain arrays become
        dimensionless.

    Raises
    ------
    ValidationError
        If the wrapped value is 0-d (use `Number`) or cannot be
        represented as a Quantity.
    """

    quantity: u.Quantity

    def __post_init__(self) -> None:
        q = as_quantity(self.quantity)
        if q.ndim == 0:
            raise ValidationError(
                "Array requires at least one dimension; use Number for scalars"
            )
        object.__setattr__(self, "quantity", q)

    @property
    def shape(self) -> tuple[int, ...]:
        """The array shape."""
        return tuple(self.quantity.shape)

    @property
    def dtype(self) -> np.dtype:
        """The (preserved) source dtype."""
        return self.quantity.dtype

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return self.quantity.ndim

    @property
    def nbytes(self) -> int:
        """Payload memory in bytes."""
        return int(self.quantity.nbytes)
