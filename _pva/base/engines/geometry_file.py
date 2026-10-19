"""The Geometry engine: reading one or more N-D HDF datasets that
share a point (or line-of-points) layout into a
:class:`~_pva.base.dataset.StackDataset` or
:class:`~_pva.base.dataset.FieldLines`.

SCHEMA (Generators > Reader): a Geometry reader is a
``generator(reader)`` handle whose ``subtype = "reader"`` lets it flow
into the same Read node as the Table readers -- a geometry file, like
a table, carries no natural windowing, so :meth:`ReadNode.evaluate`
accepts ``method='all'`` only for a Geometry generator, raising
otherwise.

File contract: one named dataset (``geometry``) holds the point
coordinates, with exactly one axis of length 3 (auto-detected, or
named explicitly via ``axis`` when the array has more than one such
axis); moving that axis last leaves either an ``(N, 3)`` array (one
point stack) or an ``(M, N, 3)`` array (``M`` lines of ``N`` points
each, NaN-padded rows allowed for lines shorter than ``N``). Every
other rank is rejected.

The three components along that axis are named by ``components``, a
comma-separated order string that is either a permutation of
``r, t, p`` (``theta``/``phi`` accepted as long forms of ``t``/``p``)
or of ``x, y, z``, case-insensitively: the spherical form takes the
three columns as ``(r, colatitude, longitude)`` directly (angles in
``angle_unit``, converted to radians); the Cartesian form converts via
:func:`~_pva.base.geometry.xyz_to_rtp`. Named ``values`` datasets are
read the same way as ``geometry`` and must each match the point shape
(``N`` for a point stack, ``(M, N)`` for lines); they attach as
dimensionless value arrays. The radial (or Cartesian) length unit is
``unit`` when given, else ``R_sun``, and the radii are converted to
``R_sun`` on the way out -- every consumer (the plot included) reads a
stack's ``r`` as bare solar radii, so a tagged-but-unconverted unit
would change nothing downstream; angles never take a length unit.
"""

from __future__ import annotations

import os
from typing import Any, ClassVar

import astropy.units as u
import numpy as np
import psi_io

from ..dataset import FieldLines, StackDataset
from ..errors import EngineError
from ..geometry import xyz_to_rtp
from ..primitives import FileRef
from ..registries import register_engine
from .abc import Engine

__all__ = ["ANGLE_UNITS", "GeometryEngine"]

#: The two angle units a spherical ``components`` order may declare.
ANGLE_UNITS: tuple[str, str] = ("rad", "deg")

#: Long-form component aliases accepted in a ``components`` string.
_COMPONENT_ALIASES: dict[str, str] = {"theta": "t", "phi": "p"}


@register_engine("geometry")
class GeometryEngine(Engine):
    """A lazy reader over one or more N-D geometry/value HDF datasets.

    Parameters
    ----------
    file : FileRef or path-like
        The HDF file this engine wraps (HDF4 ``.hdf`` or HDF5 ``.h5``).
        Identity is the path.
    geometry : str or None
        The dataset holding the point coordinates. Required at call
        time; left ``None`` before the node has a selection.
    values : sequence of str, optional
        Dataset names attached as named value arrays. Default ``()``.
    components : str, optional
        A comma-separated order over the geometry dataset's length-3
        axis: a permutation of ``r, t, p`` (``theta``/``phi`` accepted
        for ``t``/``p``) or of ``x, y, z``. Default ``'r,t,p'``.
    angle_unit : {'rad', 'deg'}, optional
        The unit of the two angle columns when ``components`` names the
        spherical frame; ignored for the Cartesian frame (its angles
        come out of :func:`~_pva.base.geometry.xyz_to_rtp` already in
        radians). Default ``'rad'``.
    axis : int, optional
        The geometry dataset's length-3 axis, overriding
        auto-detection; required only when more than one axis has
        length 3. Default ``None`` (auto-detect).
    unit : str, optional
        The geometry dataset's length unit (``r`` or ``x``/``y``/``z``).
        Default ``None`` (``R_sun``).

    Raises
    ------
    EngineError
        On an unknown ``angle_unit``.
    """

    __slots__ = (
        "_file",
        "_geometry",
        "_values",
        "_components",
        "_angle_unit",
        "_axis",
        "_unit",
        "_meta",
    )

    subtype: ClassVar[str] = "reader"

    def __init__(
        self,
        file: FileRef | os.PathLike[str] | str,
        *,
        geometry: str | None,
        values: tuple[str, ...] = (),
        components: str = "r,t,p",
        angle_unit: str = "rad",
        axis: int | None = None,
        unit: str | None = None,
    ) -> None:
        super().__init__()
        if angle_unit not in ANGLE_UNITS:
            raise EngineError(
                f"unknown geometry angle_unit {angle_unit!r}; expected one of "
                f"{ANGLE_UNITS}"
            )
        self._file = file if isinstance(file, FileRef) else FileRef(file)
        self._geometry = geometry or None
        self._values = tuple(values)
        self._components = components
        self._angle_unit = angle_unit
        self._axis = axis
        self._unit = unit or None
        self._meta: dict[str, tuple[int, ...]] | None = None

    # -- identity ------------------------------------------------------------

    @property
    def file(self) -> FileRef:
        """The wrapped file reference."""
        return self._file

    # -- lifecycle -------------------------------------------------------------

    def build(self) -> None:
        """Acquire the engine: validate the path and read every
        dataset's name/shape metadata (any rank -- an HDF4 or HDF5
        file alike).

        Raises
        ------
        EngineError
            If the file does not exist or its metadata cannot be read.
        """
        if self._built:
            return
        if not self._file.exists:
            raise EngineError(f"geometry file not found: {self._file.path}")
        try:
            meta = psi_io.read_hdf_meta(self._file.path)
        except Exception as exc:  # noqa: BLE001 -- engine boundary
            raise EngineError(
                f"geometry reader could not read {self._file.path}: {exc}"
            ) from exc
        self._meta = {entry.name: tuple(entry.shape) for entry in meta}
        self._built = True

    def dispose(self) -> None:
        """Drop the cached dataset metadata. Safe to call twice."""
        self._meta = None
        self._built = False

    # -- metadata --------------------------------------------------------------

    def dataset_names(self) -> tuple[str, ...]:
        """Every dataset's name, in file order, at any rank."""
        if not self._built:
            self.build()
        assert self._meta is not None
        return tuple(self._meta)

    # -- materialization ---------------------------------------------------

    def call(self, routine_name: str, **kwargs: Any) -> StackDataset:
        """Run one materialization.

        Parameters
        ----------
        routine_name : {'readall'}
            A geometry file supports only the windowless full read (R6:
            the Read node accepts ``method='all'`` only for a geometry
            generator).

        Returns
        -------
        StackDataset or FieldLines
            A rank-2 geometry dataset (``N``, 3) yields a
            :class:`~_pva.base.dataset.StackDataset` of ``N`` points; a
            rank-3 dataset (``M``, ``N``, 3) yields a
            :class:`~_pva.base.dataset.FieldLines` of ``M`` lines of
            ``N`` points -- either way plus one named value array per
            :attr:`values` entry.

        Raises
        ------
        EngineError
            On an unknown routine/kwarg, an unconfigured ``geometry``
            dataset, a named dataset absent from the file, a geometry
            dataset with no (or more than one) length-3 axis (unless
            ``axis`` disambiguates it), a geometry rank other than 2 or
            3, a malformed ``components`` string, an unknown ``unit``,
            a value dataset whose shape does not match the point
            shape, or any underlying read failure.
        """
        if routine_name != "readall":
            raise EngineError(
                f"geometry reader has no routine {routine_name!r}; only "
                "'readall' is supported (a geometry file carries no windowing)"
            )
        if kwargs:
            raise EngineError(
                f"geometry reader routine 'readall': unknown parameters "
                f"{sorted(kwargs)}"
            )
        if not self._built:
            self.build()
        if not self._geometry:
            raise EngineError("geometry reader: geometry dataset is not configured")
        arr = self._read_dataset(self._geometry)
        axis = self._resolve_axis(arr.shape)
        pts = np.moveaxis(arr, axis, -1)
        rank = pts.ndim
        if rank not in (2, 3):
            raise EngineError(
                f"geometry reader: geometry dataset {self._geometry!r} has rank "
                f"{rank} once its length-3 axis is located; expected 2 "
                "(points, shape (N, 3)) or 3 (lines, shape (M, N, 3))"
            )
        tokens, spherical = self._parse_components()
        canonical = ("r", "t", "p") if spherical else ("x", "y", "z")
        permuted = pts[..., [tokens.index(name) for name in canonical]]
        if self._unit:
            try:
                length_unit = u.Unit(self._unit)
            except Exception as exc:  # noqa: BLE001 -- engine boundary
                raise EngineError(
                    f"geometry reader: unknown length unit {self._unit!r}"
                ) from exc
        else:
            length_unit = u.R_sun
        if spherical:
            angle_unit = u.deg if self._angle_unit == "deg" else u.rad
            r = u.Quantity(permuted[..., 0], length_unit).to(u.R_sun)
            t = u.Quantity(permuted[..., 1], angle_unit).to(u.rad)
            p = u.Quantity(permuted[..., 2], angle_unit).to(u.rad)
        else:
            rtp = xyz_to_rtp(np.moveaxis(permuted, -1, 0))
            r = u.Quantity(rtp[0], length_unit).to(u.R_sun)
            t = u.Quantity(rtp[1], u.rad)
            p = u.Quantity(rtp[2], u.rad)
        point_shape = pts.shape[:-1]
        values: dict[str, u.Quantity] = {}
        for name in self._values:
            varr = self._read_dataset(name)
            if varr.shape != point_shape:
                raise EngineError(
                    f"geometry reader: value dataset {name!r} has shape "
                    f"{varr.shape}; expected the point shape {point_shape}"
                )
            values[name] = u.Quantity(varr)
        if rank == 2:
            return StackDataset(r, t, p, values)
        return FieldLines(r, t, p, values)

    # -- internals ---------------------------------------------------------

    def _read_dataset(self, name: str) -> np.ndarray:
        """One named dataset, as a float64 ndarray."""
        assert self._meta is not None
        if name not in self._meta:
            raise EngineError(
                f"geometry reader: dataset {name!r} not found in the file"
            )
        try:
            arr = psi_io.read_hdf_data(
                self._file.path, dataset_id=name, return_scales=False
            )
        except Exception as exc:  # noqa: BLE001 -- engine boundary
            raise EngineError(
                f"geometry reader could not read dataset {name!r} from "
                f"{self._file.path}: {exc}"
            ) from exc
        return np.asarray(arr, dtype=np.float64)

    def _resolve_axis(self, shape: tuple[int, ...]) -> int:
        """The geometry dataset's length-3 axis: ``axis`` when set
        (validated against ``shape``), else the array's unique axis of
        length 3."""
        if self._axis is not None:
            if not (0 <= self._axis < len(shape)) or shape[self._axis] != 3:
                raise EngineError(
                    f"geometry reader: axis {self._axis} is not a length-3 "
                    f"axis of shape {shape}"
                )
            return self._axis
        candidates = [i for i, size in enumerate(shape) if size == 3]
        if not candidates:
            raise EngineError(
                f"geometry reader: geometry dataset {self._geometry!r} (shape "
                f"{shape}) has no axis of length 3"
            )
        if len(candidates) > 1:
            raise EngineError(
                f"geometry reader: geometry dataset {self._geometry!r} (shape "
                f"{shape}) has multiple axes of length 3 at positions "
                f"{tuple(candidates)}; set axis to disambiguate"
            )
        return candidates[0]

    def _parse_components(self) -> tuple[tuple[str, str, str], bool]:
        """``(tokens, spherical)``: ``tokens`` is ``components`` split,
        lower-cased, and long-form-aliased; ``spherical`` is True for a
        ``{r, t, p}`` permutation, False for ``{x, y, z}``."""
        raw = [tok.strip().lower() for tok in self._components.split(",")]
        tokens = tuple(_COMPONENT_ALIASES.get(tok, tok) for tok in raw)
        if len(tokens) == 3 and set(tokens) == {"r", "t", "p"}:
            return tokens, True
        if len(tokens) == 3 and set(tokens) == {"x", "y", "z"}:
            return tokens, False
        raise EngineError(
            f"geometry reader: components {self._components!r} must be a "
            "permutation of r,t,p or x,y,z"
        )

    def __repr__(self) -> str:
        return (
            f"<GeometryEngine geometry={self._geometry!r} "
            f"file={self._file.path!r} built={self._built}>"
        )
