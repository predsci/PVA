"""The Reader engine: lazy, windowed HDF materialization via psi_io
and (raw mode) a generic h5py/HDF4 backend.

One engine class serves both reader flavors (SCHEMA, Generators > Reader),
selected by ``mode``:

- ``'raw'`` — the generic loader: any rank-1..3 HDF file, read
  through a mode-agnostic backend (h5py for ``.h5``, ``psi_io.
  read_hdf_data`` for ``.hdf``/HDF4) with full user control over axis
  interpretation: ``order`` (storage axis order), ``axes`` (the
  physical name assigned to each axis, positionally), ``scales_mode``
  (``'attached'`` reads whatever coordinate scale the file itself
  attaches; ``'index'`` forces plain ``0 .. n-1`` counts; ``'none'`` is
  the same as ``'index'`` -- documented as a distinct choice for users
  who know the file carries no coordinate concept at all), per-axis
  ``scale_overrides`` (an explicit 1-D dataset elsewhere in the file to
  use instead), a vector ``components`` axis, and a coordinate
  ``convention`` (``'psi'`` passthrough, or ``'longlat'`` — degrees
  longitude/latitude converted to native radians phi/theta, sorted
  ascending).  No unit or mesh-stagger metadata is assumed beyond what
  ``unit``/``name`` explicitly attach.
- ``'mas'`` — the model-aware path, backed by a lazy
  :class:`psi_io.PsiData` reader over one of three ``model``\\ s (MAS /
  POT3D / Custom File reader nodes): ``'mas'``, ``'pot3d'``, or
  ``'custom'``.  This path owns **all** mesh-stagger handling: the
  ``remesh`` *call* option (a per-materialization kwarg, not engine
  identity -- SCHEMA, "Read") resolves staggering to a single (main)
  mesh at read time — half → main adjacent averaging of both values and
  the staggered scales.  Staggering exists only inside this engine; the
  datasets it emits carry no concept of it.

Read configuration is **engine identity** (SCHEMA, Generators): the
target dataset id and the PsiData metadata overrides (``unit`` /
``mesh`` / ``model`` / ``name`` / ``scalar`` / ``order`` / ``axes``) —
or, in raw mode, the raw-mode interpretation kwargs (``order`` / ``axes``
/ ``scales_mode`` / ``scale_overrides`` / ``components`` /
``convention`` / ``unit`` / ``name``) — are constructor arguments — the
Reader node's parameters.  Changing any of them reinitializes the
underlying data object (the generator's identity-dirty rebuild) and
reruns every downstream materializer.  ``remesh`` is **not** identity —
it is forwarded per call by the Read node (SCHEMA § Read), so the same
engine serves both a remeshed and a staggered pull without a rebuild.

Laziness: :meth:`ReaderEngine.build` performs no *array* file I/O
beyond an existence check and cheap metadata (mas mode additionally
pre-warms both ``remesh`` domain slots for a rank-3 dataset — two small
coordinate-scale reads, so a later GUI-thread ``axis_domains(remesh=…)``
touches only cached tuples, never the file itself).  Array data is read
only inside :meth:`ReaderEngine.call`.

Materialized payloads follow the canonical conventions (SCHEMA, "Graph
Schema"): physical ``(r, t, p)`` axis order; with ``scales=True`` a
rank-3 :class:`~_pva.base.dataset.GridDataset` (missing axes of a
rank-1/2 file are padded to size 1 with a placeholder ``[0]`` scale —
placed by declared name in both modes); with ``scales=False`` a bare
:class:`~_pva.base.primitives.Array` at the file's native rank.  Source
dtypes and units are preserved — MAS payloads keep their native code
units (``MAS_b``, ``PSI_rsun``, ``PSI_angle``); raw payloads carry
``unit`` when configured, else dimensionless.

Determinism (Rule 7): identical file + identical configuration +
identical call parameters yield identical payloads — every call
re-reads from disk state.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import astropy.units as u
import numpy as np
import psi_io
from psi_io import PsiData
from psi_io.mhd_io import MetaDataWarning

from ..dataset import VECTOR_COMPONENTS, GridDataset
from ..errors import EngineError
from ..primitives import Array, FileRef
from ..registries import register_engine
from .abc import Engine

__all__ = [
    "DIMENSIONLESS_TEXT",
    "MODES",
    "ROUTINES",
    "AxisDomain",
    "ReaderEngine",
    "ReaderMetadata",
    "format_mesh",
    "main_mesh_axes",
]

#: Display text for an empty unit.
DIMENSIONLESS_TEXT = "dimensionless"

#: The two reader flavors behind the one engine class.
MODES: tuple[str, str] = ("raw", "mas")

#: The materialization routines this engine serves — one per Read
#: method (``index`` / ``value`` / ``all`` / ``points``, SCHEMA "Read").
ROUTINES: tuple[str, ...] = ("readall", "slice", "vslice", "interpolate")

#: Physical axis names, in canonical order (mirrors dataset.AXIS_NAMES,
#: abbreviated to the routine kwarg names).
_AXES: tuple[str, str, str] = ("r", "t", "p")

#: Legal ``scales_mode`` values (raw mode's scale interpretation).
_SCALES_MODES: tuple[str, str, str] = ("attached", "index", "none")

#: Legal ``components`` values (raw mode's vector-axis stripping).
_COMPONENTS_MODES: tuple[str, str, str] = ("none", "first", "last")

#: Legal ``convention`` values (raw mode's coordinate interpretation).
_CONVENTIONS: tuple[str, str] = ("psi", "longlat")

#: The windowed-read routines' known kwargs, next to ``ROUTINES``
#: (``interpolate`` has its own parameter set, handled separately).
#: ``remesh`` is legal on every windowed routine in both modes — it is
#: simply ignored in raw mode.
_ROUTINE_KWARGS: dict[str, frozenset[str]] = {
    "readall": frozenset({"scales", "remesh"}),
    "slice": frozenset({"r", "t", "p", "scales", "remesh"}),
    "vslice": frozenset({"r", "t", "p", "scales", "remesh"}),
}


def _is_point(window: tuple[float, float] | None) -> bool:
    """Whether a normalized value window names one coordinate (lo == hi)."""
    return window is not None and window[0] == window[1]


def _place_by_name(
    data: Any, scale_arrays: Sequence[Any], names: tuple[str, ...] | None
) -> tuple[Any, list[Any]]:
    """Place a read result's axes into canonical physical ``(r, t, p)``
    order (module docstring).

    When ``names`` is given, each axis is placed by the scale name it
    carries, wherever it sits in ``data``'s own axis order; a physical
    axis with no matching name is padded to size 1 with a placeholder
    ``[0]`` scale.  When ``names is None`` the fallback is purely
    positional: ``data``'s existing axes are assumed to already be a
    ``(r, t, p)`` prefix and any missing trailing axes are padded the
    same way.

    Parameters
    ----------
    data : ndarray
        The read values, rank ``len(names)`` (named placement) or the
        file's native rank (positional fallback).
    scale_arrays : sequence
        One 1-D scale array per axis of ``data``, in the same axis
        order as ``data`` itself (and, when named, as ``names``).
    names : tuple of str, optional
        The scale name carried by each axis of ``data``, in ``data``'s
        own axis order; ``None`` selects the positional fallback.

    Returns
    -------
    (data3, scales3)
        ``data3`` is ``data`` reshaped/transposed to rank-3 physical
        ``(r, t, p)`` order; ``scales3`` is the corresponding
        ``[r_scale, t_scale, p_scale]`` list (a placeholder
        ``np.zeros(1)`` for any axis not present).

    Raises
    ------
    EngineError
        On a name in ``names`` that is not one of ``_AXES``, or a name
        repeated more than once.
    """
    scales = list(scale_arrays)
    if names is None:
        while len(scales) < 3:
            scales.append(np.zeros(1))
        data3 = data.reshape(tuple(data.shape) + (1,) * (3 - data.ndim))
        return data3, scales

    seen: set[str] = set()
    for n in names:
        if n not in _AXES:
            raise EngineError(
                f"reader: unknown scale name {n!r}; expected one of {_AXES}"
            )
        if n in seen:
            raise EngineError(f"reader: duplicate scale name {n!r}")
        seen.add(n)

    name_to_src = {n: i for i, n in enumerate(names)}
    present_sorted = sorted(names, key=_AXES.index)
    src_axes = [name_to_src[n] for n in present_sorted]
    moved = np.moveaxis(data, src_axes, list(range(len(src_axes))))
    for axis_index, axis_name in enumerate(_AXES):
        if axis_name not in seen:
            moved = np.expand_dims(moved, axis=axis_index)
    scales3 = [
        scales[name_to_src[axis_name]] if axis_name in name_to_src else np.zeros(1)
        for axis_name in _AXES
    ]
    return moved, scales3


@dataclass(frozen=True, slots=True)
class AxisDomain:
    """One axis's parameter domain, exposed for interface refresh.

    Parameters
    ----------
    name : str
        The physical axis name (``'r'`` / ``'t'`` / ``'p'``).
    size : int
        The number of grid points along the axis (index domain
        ``0 .. size - 1``).
    lo, hi : float or None
        The scale's value range (value domain for vslice windows), or
        None when the file carries no scale for the axis.
    unit : astropy.units.UnitBase or None
        The scale's native unit (mas mode), or None (raw mode).
    """

    name: str
    size: int
    lo: float | None
    hi: float | None
    unit: u.UnitBase | None


@dataclass(frozen=True, slots=True)
class ReaderMetadata:
    """The metadata a built reader actually resolved.

    Parameters
    ----------
    name : str
        The value-array (variable) name.
    unit : str
        The unit text (``"dimensionless"`` when empty).
    mesh : str or None
        The per-axis staggering in r/theta/phi order (``"HMM"``), or
        None when the reader has no mesh concept (raw mode).
    """

    name: str
    unit: str
    mesh: str | None


def format_mesh(halves: Any) -> str:
    """Format per-axis half-mesh flags (r, theta, phi order) as the
    uppercase staggering string, ``H`` for a half mesh and ``M`` for a
    main mesh (``[True, False, False]`` -> ``"HMM"``)."""
    return "".join("H" if half else "M" for half in halves)


def main_mesh_axes(handle: object) -> tuple[bool, ...] | None:
    """Per-axis "on the main mesh" flags (r, theta, phi order) for a
    reader-shaped ``handle``, read from its resolved mesh staggering
    (:meth:`ReaderEngine.resolved_metadata`, ``"HMM"`` -> ``(False,
    True, True)``); ``None`` when the staggering is unknown -- a
    handle without ``resolved_metadata``, a raw-mode reader, or a
    probe failure (never raises).  The shared test consumers use to
    find which of several staggered files carries the *actual* main
    mesh along an axis (Vector Field's merged scales, the Tracer's
    polarity-boundary radii) instead of an averaged half mesh."""
    resolved = getattr(handle, "resolved_metadata", None)
    if resolved is None:
        return None
    try:
        mesh = resolved().mesh
    except Exception:  # noqa: BLE001 -- a probe failure is "unknown"
        return None
    if not mesh:
        return None
    return tuple(ch.upper() == "M" for ch in str(mesh))


@register_engine("reader")
class ReaderEngine(Engine):
    """A lazy windowed reader over one HDF file.

    Parameters
    ----------
    file : FileRef or path-like
        The HDF file this engine wraps.  Identity is the path.
    mode : {'raw', 'mas'}, optional
        The reader flavor (module docstring).  Default ``'raw'``.
    model : {'mas', 'pot3d', 'custom'}, optional
        The :class:`psi_io.PsiData` model for mas mode.  Default
        ``'mas'``.
    target : str, optional
        Which HDF dataset id to materialize; ``None`` selects the
        file's default dataset.
    unit : str, optional
        Mas mode: a PsiData metadata override (the quantity unit).  Raw
        mode: the unit attached to the emitted values (dimensionless
        when unset).
    mesh : str, optional
        Mas mode only: a PsiData metadata override (the declared mesh
        staggering).
    name : str, optional
        Mas mode: a PsiData metadata override (the variable name); for
        ``model='mas'``/``'pot3d'`` a blank value (the default) lets
        psi_io infer the variable from the file name, for
        ``model='custom'`` it is the variable name outright.  Raw mode:
        the emitted value array's label (defaults to the resolved
        target dataset id).
    scalar : bool, optional
        Mas mode only: a PsiData metadata override (whether the
        variable is a scalar field; required for ``model='custom'``
        unless the file carries it as an attribute).
    order : str, optional
        ``'F'`` or ``'C'``.  Mas mode: a PsiData metadata override (the
        array memory order; required for ``model='custom'`` unless the
        file carries it as an attribute).  Raw mode: whether
        the read array's axis 0 is the *first* (``'F'``, the default)
        or the *last* (``'C'``) entry of ``axes`` — a full axis
        reversal is applied for ``'C'`` before axis names are assigned.
    axes : str or sequence of str, optional
        The physical axis name assigned to each of the (order-
        corrected) array's axes, positionally, comma-separated when a
        string (whitespace stripped, blank entries dropped).  Mas mode:
        passed to :class:`psi_io.PsiData` as its own ``scales=`` kwarg
        (required for ``model='custom'`` unless the file carries it as
        an attribute).  Raw mode: drives :func:`_place_by_name`
        directly — no PsiData involved.
    scales_mode : {'attached', 'index', 'none'}, optional
        Raw mode only: how each named axis's coordinate values
        are derived — ``'attached'`` (the default) reads whatever scale
        the file itself attaches to that axis (falling back to a plain
        index count when none is attached); ``'index'`` and ``'none'``
        both force a plain ``0 .. n-1`` index count regardless of any
        attached scale (kept as two distinct choices for the user: a
        file known to carry no coordinate concept at all reads more
        clearly as ``'none'``).
    scale_overrides : mapping of str to str, optional
        Raw mode only: ``{axis_name: dataset_name}`` — read
        that 1-D dataset elsewhere in the file as the named axis's
        coordinate scale instead of whatever :attr:`scales_mode` would
        otherwise resolve (:meth:`scale_candidates` lists the eligible
        1-D dataset names).
    components : {'none', 'first', 'last'}, optional
        Raw mode only: the read array carries an extra,
        non-coordinate axis of length N >= 2 at its first or last
        position (before any ``order`` reversal is applied to the
        *named* axes -- the components axis itself is never reversed);
        stripped out and emitted as N named value arrays instead of
        one -- the canonical ``VECTOR_COMPONENTS`` keys (a ``GridDataset``
        "vector" variant) when N == 3, else ``f"{name}_{k}"`` for
        component index ``k`` in ``0 .. N-1`` (a "multi" variant).
        Default ``'none'`` (a plain scalar field).
    convention : {'psi', 'longlat'}, optional
        Raw mode only: ``'psi'`` (the default) leaves the
        resolved ``t``/``p`` coordinate values as read; ``'longlat'``
        interprets them as degrees latitude/longitude (``t`` = lat,
        ``p`` = lon) and converts to native radians
        (``phi = deg2rad(lon)``, ``theta = deg2rad(90 - lat)``),
        sorting each axis ascending (flipping the corresponding data
        axis to match) when the converted values come out descending.

    Raises
    ------
    EngineError
        On an unknown mode, a mas-only option (``mesh`` / ``scalar`` /
        ``model`` other than ``'mas'``) given in raw mode, or a
        raw-only option (``scales_mode`` / ``scale_overrides`` /
        ``components`` / ``convention``, away from their defaults)
        given in mas mode.

    Notes
    -----
    No array data is read at construction or :meth:`build`; see the
    module docstring for the laziness contract.
    """

    __slots__ = (
        "_file",
        "_mode",
        "_model",
        "_target",
        "_unit",
        "_mesh",
        "_name",
        "_scalar",
        "_order",
        "_axes",
        "_scales_mode",
        "_scale_overrides",
        "_components",
        "_convention",
        "_meta",
        "_resolved_target",
        "_reader",
        "_domains",
    )

    subtype: ClassVar[str] = "reader"

    def __init__(
        self,
        file: FileRef | os.PathLike[str] | str,
        mode: str = "raw",
        model: str = "mas",
        *,
        target: str | None = None,
        unit: str | None = None,
        mesh: str | None = None,
        name: str | None = None,
        scalar: bool | None = None,
        order: str | None = None,
        axes: str | Sequence[str] | None = None,
        scales_mode: str = "attached",
        scale_overrides: dict[str, str] | None = None,
        components: str = "none",
        convention: str = "psi",
    ) -> None:
        super().__init__()
        if mode not in MODES:
            raise EngineError(f"unknown reader mode {mode!r}; expected one of {MODES}")
        # The node layer forwards a cleared STR param as "" rather than
        # None; treat it the same as "not overridden".
        unit = unit or None
        mesh = mesh or None
        name = name or None
        order = order or None
        axes = self._parse_scales(axes)
        if scales_mode not in _SCALES_MODES:
            raise EngineError(
                f"unknown scales_mode {scales_mode!r}; expected one of {_SCALES_MODES}"
            )
        if components not in _COMPONENTS_MODES:
            raise EngineError(
                f"unknown components {components!r}; expected one of "
                f"{_COMPONENTS_MODES}"
            )
        if convention not in _CONVENTIONS:
            raise EngineError(
                f"unknown convention {convention!r}; expected one of {_CONVENTIONS}"
            )
        if mode == "raw":
            if mesh is not None or scalar is not None or model != "mas":
                raise EngineError(
                    "mesh / scalar / model configure the model-aware PsiData "
                    "reader and apply only to the mas reader mode"
                )
        else:
            if (
                scales_mode != "attached"
                or scale_overrides is not None
                or components != "none"
                or convention != "psi"
            ):
                raise EngineError(
                    "scales_mode / scale_overrides / components / convention "
                    "configure the raw generic reader and apply only to the "
                    "raw reader mode"
                )
        self._file = file if isinstance(file, FileRef) else FileRef(file)
        self._mode = mode
        self._model = model
        self._target = target or None
        self._unit = unit
        self._mesh = mesh
        self._name = name
        self._scalar = scalar
        self._order = order
        self._axes = axes
        self._scales_mode = scales_mode
        self._scale_overrides = dict(scale_overrides) if scale_overrides else None
        self._components = components
        self._convention = convention
        self._meta: list[Any] | None = None
        self._resolved_target: str | None = None
        self._reader: Any | None = None
        #: Cached axis domains, keyed by the ``remesh`` flag they were
        #: computed under (mas mode only has more than one entry).
        self._domains: dict[bool, tuple[AxisDomain, ...]] = {}

    @staticmethod
    def _parse_scales(
        scales: str | Sequence[str] | None,
    ) -> tuple[str, ...] | None:
        """Normalize an ``axes`` override: a comma-separated string
        (``"r, t, p"``, whitespace stripped, blank entries dropped) or
        any other sequence of names becomes a tuple; ``None`` or an
        all-blank string stays "not overridden" (``None``)."""
        if scales is None:
            return None
        if isinstance(scales, str):
            parts = [part.strip() for part in scales.split(",") if part.strip()]
            return tuple(parts) or None
        return tuple(scales)

    # -- identity ----------------------------------------------------------

    @property
    def file(self) -> FileRef:
        """The wrapped file reference."""
        return self._file

    @property
    def mode(self) -> str:
        """The reader flavor: ``'raw'`` or ``'mas'``."""
        return self._mode

    @property
    def model(self) -> str:
        """The configured PsiData model (``'mas'`` / ``'pot3d'`` /
        ``'custom'``); meaningless in raw mode, where it stays the
        constructor default (``'mas'``) but is never used."""
        return self._model

    @property
    def target(self) -> str | None:
        """The configured HDF dataset id (None → the file default)."""
        return self._target

    @property
    def value_names(self) -> tuple[str, ...]:
        """This engine's own value-array name(s) -- the key(s) a
        windowless read (:meth:`call`) would carry on its
        :class:`~_pva.base.dataset.GridDataset`: the mas mode's resolved
        PsiData variable name, or raw mode's configured/labeled name --
        the canonical :data:`~_pva.base.dataset.VECTOR_COMPONENTS` keys
        when ``components`` splits exactly three ways, else
        ``f"{name}_{k}"`` per component index
        (:meth:`_split_components`'s own labeling, computed here from
        cheap shape-only metadata -- no array data is read). Used by
        :class:`~_pva.base.engines.vector_field.VectorFieldEngine` to
        resolve a member's own value name (builds the engine if not
        already built)."""
        if not self._built:
            self.build()
        if self._mode == "mas":
            return (str(self._mas_reader().name),)
        name = self._name or self._resolved_target
        if self._components == "none":
            return (name,)
        meta = self._dataset_meta(self._resolved_target)
        shape, _ = self._raw_scale_metadata(meta)
        axis = 0 if self._components == "first" else len(shape) - 1
        n = shape[axis]
        if n == 3:
            return VECTOR_COMPONENTS
        return tuple(f"{name}_{k}" for k in range(n))

    def resolved_metadata(self) -> ReaderMetadata:
        """The name, unit, and mesh the built reader resolved (explicit
        overrides over file attributes over the model table); builds the
        engine if needed."""
        if not self._built:
            self.build()
        if self._mode == "mas":
            reader = self._mas_reader()
            return ReaderMetadata(
                str(reader.name),
                str(reader.unit) or DIMENSIONLESS_TEXT,
                format_mesh(reader.mesh),
            )
        return ReaderMetadata(
            self._name or str(self._resolved_target),
            str(self._unit) if self._unit not in (None, "") else DIMENSIONLESS_TEXT,
            None,
        )

    # -- lifecycle ---------------------------------------------------------

    def build(self) -> None:
        """Acquire the engine: validate the path and read metadata.

        Reads the file's dataset metadata (:func:`psi_io.read_hdf_meta`
        — names, shapes, scale ranges) and, in mas mode, opens the lazy
        :class:`psi_io.PsiData` reader and eagerly computes its axis
        domains for both ``remesh`` slots on a rank-3 dataset (a
        GUI-thread ``axis_domains(remesh=…)`` call must never touch the
        file — reading the small coordinate scales here, once, on the
        worker thread, is what makes that true).  Neither touches
        *array* data (the laziness contract — see the module and class
        docstrings).

        Raises
        ------
        EngineError
            If the file does not exist, its metadata cannot be read, or
            (mas mode) its coordinate scales cannot be read.
        """
        if self._built:
            return
        if not self._file.exists:
            raise EngineError(f"reader file not found: {self._file.path}")
        self._metadata()  # populates self._meta
        self._resolved_target = (
            self._target if self._target is not None else self._dataset_meta(None).name
        )
        if self._mode == "mas":
            self._reader = self._mas_reader()
            self._domains[False] = self._mas_axis_domains(False)
            if len(self._domains[False]) == 3:
                self._domains[True] = self._mas_axis_domains(True)
        self._built = True

    def dispose(self) -> None:
        """Release the PsiData reader and cached metadata.  Safe to
        call twice."""
        reader, self._reader = self._reader, None
        if reader is not None:
            try:
                reader.close()
            except Exception as exc:  # noqa: BLE001 -- best-effort teardown
                warnings.warn(
                    f"reader close failed for {self._file.path}: {exc}",
                    stacklevel=2,
                )
        self._meta = None
        self._resolved_target = None
        self._domains = {}
        self._built = False

    # -- metadata / parameter domains --------------------------------------

    def dataset_names(self) -> tuple[str, ...]:
        """The HDF dataset ids in the file (the ``target`` domain)."""
        return tuple(m.name for m in self._metadata())

    def scale_candidates(self) -> tuple[str, ...]:
        """The file's 1-D dataset names — the eligible values for a
        raw-mode ``scale_overrides`` entry (Custom 3D File's ``scale_r``
        / ``scale_t`` / ``scale_p`` CHOICEs)."""
        if not self._built:
            self.build()
        return tuple(m.name for m in self._metadata() if len(m.shape) == 1)

    def axis_domains(
        self, target: str | None = None, *, remesh: bool = False
    ) -> tuple[AxisDomain, ...]:
        """Per-axis domains, in physical ``(r, t, p)`` order.

        In mas mode the domains are computed from the live PsiData
        reader's coordinate scales with ``remesh`` applied, so a
        half-mesh axis reports its *remeshed* size and value range (and
        the scale's true unit) rather than the raw staggered file
        values — cached independently per ``remesh`` flag (the
        domains must reflect what a call with that flag actually
        reads).  In raw mode (or when probing a ``target`` other than
        the engine's configured one) domains come from the file's cheap
        dataset metadata; ``remesh`` is meaningless there and ignored.

        Parameters
        ----------
        target : str, optional
            The HDF dataset id; None selects the engine's configured
            target (which in turn defaults to the file's default
            dataset).
        remesh : bool, optional
            Mas mode only: resolve staggering to the main mesh before
            reporting domains.  Default False.

        Returns
        -------
        tuple of AxisDomain
            One entry per axis of the dataset (rank 1..3).
        """
        if not self._built:
            self.build()
        resolved = target if target is not None else self._resolved_target
        if resolved != self._resolved_target:
            return self._raw_axis_domains(self._dataset_meta(resolved))
        cached = self._domains.get(remesh)
        if cached is None:
            cached = (
                self._mas_axis_domains(remesh)
                if self._mode == "mas"
                else self._raw_axis_domains(self._dataset_meta(resolved))
            )
            self._domains[remesh] = cached
        return cached

    def _raw_axis_domains(self, meta: Any) -> tuple[AxisDomain, ...]:
        """Domains through the raw-mode placement pipeline (``order`` /
        ``axes`` / ``scales_mode`` / ``scale_overrides`` /
        ``components`` / ``convention``), reading only cheap per-axis
        scale metadata/arrays -- never the main N-D value array (the
        laziness contract).  One entry per axis named in ``axes``, in
        fixed physical ``(r, t, p)`` order (not ``axes``'s own
        declaration order) -- unnamed axes are simply absent, as
        expected for a rank-1/2 file.
        """
        shape, raw_scales = self._raw_scale_metadata(meta)
        shape, raw_scales = self._strip_components_shape(shape, raw_scales)
        axes_names = self._axes_for(len(shape))
        resolved = self._resolve_raw_scales(raw_scales, axes_names, shape)
        resolved = self._convert_longlat_values(axes_names, resolved)
        domains: list[AxisDomain] = []
        for axis_name in _AXES:
            if axis_name not in axes_names:
                continue
            i = axes_names.index(axis_name)
            values = np.atleast_1d(np.asarray(resolved[i], dtype=np.float64))
            lo, hi = sorted((float(values.min()), float(values.max())))
            domains.append(AxisDomain(axis_name, int(shape[i]), lo, hi, None))
        return tuple(domains)

    def _raw_scale_metadata(
        self, meta: Any
    ) -> tuple[tuple[int, ...], list[np.ndarray | None]]:
        """The dataset's (order-uncorrected) shape and per-axis scale
        arrays, read as cheaply as the format allows: h5py's attached
        dimension scales for ``.h5`` (small 1-D arrays, never the main
        dataset); the metadata's ``imin``/``imax`` endpoints (a 2-point
        proxy -- domains only ever need the range) for HDF4.  ``order``
        is applied here too (reversal), matching :meth:`_apply_order`.
        """
        ext = os.path.splitext(str(self._file.path))[1].lower()
        if ext == ".h5":
            import h5py

            with h5py.File(self._file.path, "r") as f:
                dset = f[meta.name]
                shape = tuple(dset.shape)
                scales: list[np.ndarray | None] = []
                for i in range(dset.ndim):
                    dim = dset.dims[i]
                    if len(dim) > 0:
                        scale_ds = next(iter(dim.values()))
                        scales.append(np.asarray(scale_ds[...], dtype=np.float64))
                    else:
                        scales.append(None)
        else:
            shape = tuple(meta.shape)
            scale_meta = list(getattr(meta, "scales", ()) or ())
            scales = []
            for i in range(len(shape)):
                if i < len(scale_meta):
                    sm = scale_meta[i]
                    scales.append(np.array([float(sm.imin), float(sm.imax)]))
                else:
                    scales.append(None)
        if self._order == "C":
            shape = tuple(reversed(shape))
            scales = list(reversed(scales))
        return shape, scales

    def _strip_components_shape(
        self, shape: tuple[int, ...], scales: list[np.ndarray | None]
    ) -> tuple[tuple[int, ...], list[np.ndarray | None]]:
        """Drop the ``components`` vector axis (if any) from a shape /
        parallel-scales pair -- the shape-only counterpart of
        :meth:`_split_components`."""
        if self._components == "none":
            return shape, scales
        axis = 0 if self._components == "first" else len(shape) - 1
        if shape[axis] < 2:
            raise EngineError(
                f"reader: components={self._components!r} expects an axis "
                f"of length >= 2; got {shape[axis]} on axis {axis}"
            )
        reduced_shape = tuple(s for i, s in enumerate(shape) if i != axis)
        reduced_scales = [s for i, s in enumerate(scales) if i != axis]
        return reduced_shape, reduced_scales

    def _axes_for(self, reduced_ndim: int) -> tuple[str, ...]:
        """The (validated) physical axis names for a coordinate-axis
        count of ``reduced_ndim`` (after any ``components`` axis is
        removed): the configured ``axes``, or the ``_AXES`` prefix when
        unconfigured."""
        axes_names = self._axes or tuple(_AXES[:reduced_ndim])
        if len(axes_names) != reduced_ndim:
            raise EngineError(
                f"reader: {reduced_ndim} coordinate axis(es) but "
                f"{len(axes_names)} axis name(s) given in 'axes'"
            )
        return axes_names

    def _convert_longlat_values(
        self, axes_names: tuple[str, ...], values: list[np.ndarray]
    ) -> list[np.ndarray]:
        """``convention == 'longlat'``: convert the ``t`` (latitude,
        degrees) / ``p`` (longitude, degrees) entries of ``values`` to
        native radians (``theta = deg2rad(90 - lat)``,
        ``phi = deg2rad(lon)``); a no-op for ``'psi'`` or an axis not
        present.  Pure value conversion -- ordering/sorting is the
        caller's concern (:meth:`_raw_axis_domains` only needs the
        range; :meth:`_apply_convention` additionally sorts and flips
        the matching data axis)."""
        if self._convention != "longlat":
            return values
        out = list(values)
        for i, axis_name in enumerate(axes_names):
            if axis_name == "t":
                out[i] = np.deg2rad(90.0 - np.asarray(values[i], dtype=np.float64))
            elif axis_name == "p":
                out[i] = np.deg2rad(np.asarray(values[i], dtype=np.float64))
        return out

    def _mas_axis_domains(self, remesh: bool) -> tuple[AxisDomain, ...]:
        """Domains from the live PsiData reader's scales, remeshed per
        ``remesh``."""
        reader = self._mas_reader()
        mesh_target = "main" if remesh else None
        domains: list[AxisDomain] = []
        try:
            for name, scale in zip(reader.scales._fields, reader.scales):
                values = scale.read(mesh=mesh_target)
                lo, hi = sorted((float(values.value.min()), float(values.value.max())))
                domains.append(
                    AxisDomain(str(name), int(values.size), lo, hi, values.unit)
                )
        except EngineError:
            raise
        except Exception as exc:  # noqa: BLE001 -- engine boundary
            raise EngineError(
                f"cannot read coordinate scales from {self._file.path}: {exc}"
            ) from exc
        return tuple(domains)

    # -- materialization ---------------------------------------------------

    def call(self, routine_name: str, **kwargs: Any) -> GridDataset | Array:
        """Run one materialization.

        Parameters
        ----------
        routine_name : {'readall', 'slice', 'vslice', 'interpolate'}
            Full read, index-space or value-space windowing, or point
            interpolation.  ``readall`` is windowless ``slice``.
        **kwargs
            The materializer's forwarded dictionary:

            - ``r`` / ``t`` / ``p`` (slice / vslice) — optional
              per-axis windows.  For ``slice`` each is an inclusive
              ``(lo, hi)`` index pair; for ``vslice`` an inclusive
              ``(lo, hi)`` value pair (a length-2 Quantity when the
              parameter carries a unit) — the returned window *covers*
              the value range with grid points, per psi_io semantics
              (mas mode) or plain value clipping (raw mode).  An equal
              pair ``(v, v)`` names one coordinate instead: that axis
              comes back at size 1, linearly interpolated to ``v``
              (psi_io's scalar ``vslice`` in mas mode, the same rule in
              raw mode), and its scale is ``v``.
            - ``scales`` (bool, readall / slice / vslice) — True
              (default): return a :class:`GridDataset` with the
              coordinate scales; False: return a bare :class:`Array`.
            - ``remesh`` (bool, readall / slice / vslice) — mas mode
              only: resolve mesh staggering to the main mesh for this
              call; ignored in raw mode.
            - ``points`` (interpolate) — a ``(3, N)`` array of (r, t, p)
              positions in the file's native scale units; the return is
              a bare :class:`Array` of the N interpolated values.

        Returns
        -------
        GridDataset or Array
            Per ``scales`` (windowed reads), in physical axis order;
            always an :class:`Array` for ``interpolate``.

        Raises
        ------
        EngineError
            On unknown routine or kwarg, a window on a missing axis,
            out-of-range indices, malformed interpolation points, or
            any underlying read failure.
        """
        if routine_name not in ROUTINES:
            raise EngineError(
                f"reader has no routine {routine_name!r}; expected one of {ROUTINES}"
            )
        if not self._built:
            self.build()
        if routine_name == "interpolate":
            return self._call_interpolate(kwargs)
        return self._windowed_read(routine_name, kwargs)

    def _windowed_read(
        self, routine_name: str, kwargs: dict[str, Any]
    ) -> GridDataset | Array:
        """The shared body of ``readall`` / ``slice`` / ``vslice``:
        validate kwargs, normalize the per-axis windows, dispatch to
        the mas/raw backend, and wrap the result."""
        unknown = set(kwargs) - _ROUTINE_KWARGS[routine_name]
        if unknown:
            raise EngineError(
                f"reader routine {routine_name!r}: unknown parameters {sorted(unknown)}"
            )
        want_scales = bool(kwargs.get("scales", True))
        remesh = bool(kwargs.get("remesh", False))

        domains = self.axis_domains(remesh=remesh)
        rank = len(domains)
        by_name = {d.name: d for d in domains}
        for axis_name in _AXES:
            window = kwargs.get(axis_name)
            if window is not None and axis_name not in by_name:
                raise EngineError(
                    f"axis {axis_name!r}: dataset has rank {rank}; no such axis"
                )
        # Windows map to domains **by name** (A: a rank-1/2 file's
        # scales need not be a (r, t, p) prefix — see _place_by_name);
        # args are assembled in the file's own axis order (``domains``),
        # each drawn from the window given for that domain's name.
        if routine_name == "vslice":
            args = [self._value_window(kwargs.get(d.name), d) for d in domains]
        else:  # readall (windowless) and slice share the index path
            args = [self._index_window(kwargs.get(d.name), d) for d in domains]

        if self._mode == "mas":
            data, scale_arrays, name, names = self._call_mas(
                routine_name, args, want_scales, remesh
            )
            return self._payload(data, scale_arrays, name, names)
        return self._call_raw(routine_name, domains, args, want_scales)

    # -- window normalization ----------------------------------------------

    @staticmethod
    def _pair(window: Any, axis: str) -> tuple[Any, Any]:
        """Normalize a window to a validated (lo, hi) pair."""
        if isinstance(window, u.Quantity):
            values = np.atleast_1d(window)
            if values.size != 2:
                raise EngineError(
                    f"axis {axis!r}: a window must be a (lo, hi) pair; got {window!r}"
                )
            return values[0], values[1]
        if isinstance(window, Sequence) and not isinstance(window, str):
            if len(window) != 2:
                raise EngineError(
                    f"axis {axis!r}: a window must be a (lo, hi) pair; got {window!r}"
                )
            return window[0], window[1]
        raise EngineError(
            f"axis {axis!r}: a window must be a (lo, hi) pair; got {window!r}"
        )

    def _index_window(self, window: Any, domain: AxisDomain) -> tuple[int, int] | None:
        """An inclusive index pair → psi_io's half-open form, validated."""
        if window is None:
            return None
        if isinstance(window, u.Quantity):
            raise EngineError(
                f"axis {domain.name!r}: slice windows are index-space and carry no unit"
            )
        lo, hi = self._pair(window, domain.name)
        try:
            lo_i, hi_i = int(lo), int(hi)
        except (TypeError, ValueError) as exc:
            raise EngineError(
                f"axis {domain.name!r}: slice window endpoints must be "
                f"integers; got ({lo!r}, {hi!r})"
            ) from exc
        if float(lo_i) != float(lo) or float(hi_i) != float(hi):
            raise EngineError(
                f"axis {domain.name!r}: slice window endpoints must be "
                f"integers; got ({lo!r}, {hi!r})"
            )
        if not (0 <= lo_i <= hi_i < domain.size):
            raise EngineError(
                f"axis {domain.name!r}: index window ({lo_i}, {hi_i}) outside "
                f"0..{domain.size - 1}"
            )
        return (lo_i, hi_i + 1)

    def _value_window(
        self, window: Any, domain: AxisDomain
    ) -> tuple[float, float] | None:
        """A value pair (Quantity or bare) → the axis's native values."""
        if window is None:
            return None
        lo, hi = self._pair(window, domain.name)
        if isinstance(lo, u.Quantity) or isinstance(hi, u.Quantity):
            q = u.Quantity([lo, hi])
            if domain.unit is not None:
                try:
                    values = q.to(domain.unit).value
                except u.UnitConversionError as exc:
                    raise EngineError(
                        f"axis {domain.name!r}: cannot convert window unit "
                        f"{q.unit} to the native scale unit {domain.unit}"
                    ) from exc
            elif q.unit.physical_type == "dimensionless":
                values = q.value
            else:
                raise EngineError(
                    f"axis {domain.name!r}: the raw reader has no unit "
                    f"metadata; give a bare (lo, hi) value pair, not {q.unit}"
                )
            return (float(values[0]), float(values[1]))
        try:
            return (float(lo), float(hi))
        except (TypeError, ValueError) as exc:
            raise EngineError(
                f"axis {domain.name!r}: vslice window endpoints must be "
                f"numbers; got ({lo!r}, {hi!r})"
            ) from exc

    # -- mas backend ---------------------------------------------------------

    def _call_mas(
        self,
        routine_name: str,
        args: list[Any],
        want_scales: bool,
        remesh: bool,
    ) -> tuple[Any, list[Any] | None, str, tuple[str, ...]]:
        """Windowed read through the built PsiData reader (stagger-aware).

        Also returns the axis names the reader's scales carry
        (``reader.scales._fields``, module docstring) — the names
        :meth:`_payload` places ``data``'s axes by, in the same order
        as ``data`` and ``scale_arrays`` themselves.

        A ``vslice`` value window beyond the scale's extent clips to
        the extent (``bounds_error=False``) rather than raising --
        a unit-converted window can land a hair outside the file's
        native range (rounding in the source/target units) while still
        meaning "the whole first/last cell".  ``read`` (index windows)
        takes no such kwarg and is left as-is.
        """
        reader = self._mas_reader()
        mesh = "main" if remesh else None
        kwargs: dict[str, Any] = {"mesh": mesh, "order": "C", "scales": want_scales}
        if routine_name == "vslice":
            method = reader.vslice
            kwargs["bounds_error"] = False
            # An equal (v, v) pair is one coordinate: psi_io's scalar
            # axis argument interpolates to a single sample.
            args = [w[0] if _is_point(w) else w for w in args]
        else:
            method = reader.read
        try:
            out = method(*args, **kwargs)
        except EngineError:
            raise
        except Exception as exc:  # noqa: BLE001 -- engine boundary
            raise EngineError(
                f"reader {routine_name} failed on {self._file.path}: {exc}"
            ) from exc
        if want_scales:
            data, *scale_arrays = out
        else:
            data, scale_arrays = out, None
        names = tuple(str(n) for n in reader.scales._fields)
        return data, scale_arrays, str(reader.name), names

    # -- raw generic backend -------------------------------------------------

    @staticmethod
    def _value_window_to_index(
        scale: Any, window: tuple[float, float]
    ) -> tuple[int, int]:
        """The inclusive index range that *covers* value ``window``
        against ``scale`` (ascending or descending, per psi_io's own
        vslice semantics) -- the raw generic backend's value-space
        windowing (mas mode's PsiData does this internally).  An equal
        pair is a point; see :meth:`_point_weights`."""
        values = np.asarray(scale, dtype=np.float64)
        lo, hi = sorted(window)
        ascending = values.size < 2 or values[-1] >= values[0]
        ordered = values if ascending else values[::-1]
        i0 = int(np.searchsorted(ordered, lo, side="right")) - 1
        i0 = max(i0, 0)
        i1 = int(np.searchsorted(ordered, hi, side="left"))
        i1 = min(i1, ordered.size - 1)
        i1 = max(i1, i0)
        if not ascending:
            n = values.size
            i0, i1 = n - 1 - i1, n - 1 - i0
        return i0, i1

    @staticmethod
    def _point_weights(scale: Any, value: float) -> tuple[int, int, float]:
        """The two bracketing indices ``(i0, i1)`` and the weight ``w`` of
        ``i1`` for a linear interpolation of ``value`` against ``scale``
        (ascending or descending, like ``_value_window_to_index``).  A value
        beyond the scale's extent clamps to the end sample (``i0 == i1``,
        ``w == 0``); a value on a grid point likewise returns that sample."""
        i0, i1 = ReaderEngine._value_window_to_index(scale, (value, value))
        if i0 == i1:
            return i0, i0, 0.0
        s = np.asarray(scale, dtype=np.float64)
        return i0, i1, float((value - s[i0]) / (s[i1] - s[i0]))

    @staticmethod
    def _point_axis(
        scale: Any, value: float
    ) -> tuple[int, int, float, np.ndarray]:
        """:meth:`_point_weights` plus the size-1 scale the collapsed axis
        carries: the requested value when it lies within the scale's
        extent, the clamped end value otherwise."""
        i0, i1, w = ReaderEngine._point_weights(scale, value)
        s = np.asarray(scale, dtype=np.float64)
        inside = s.min() <= value <= s.max()
        return i0, i1, w, np.asarray([value if inside else s[i0]])

    @staticmethod
    def _collapse_points(
        parts: list[np.ndarray],
        points: dict[int, tuple[int, int, float, np.ndarray]],
    ) -> list[np.ndarray]:
        """Replace each point axis of every part by its interpolated
        sample, keeping the axis at size 1."""
        out = []
        for part in parts:
            for pos, (i0, i1, w, _) in points.items():
                lower = np.take(part, [i0], axis=pos)
                part = lower if i0 == i1 else (
                    lower * (1 - w) + np.take(part, [i1], axis=pos) * w
                )
            out.append(part)
        return out

    def _call_raw(
        self,
        routine_name: str,
        domains: tuple[AxisDomain, ...],
        args: list[Any],
        want_scales: bool,
    ) -> GridDataset | Array:
        """Full read + in-memory windowing through the generic raw
        backend (module docstring): every raw-mode interpretation kwarg
        (``order`` / ``axes`` / ``scales_mode`` / ``scale_overrides`` /
        ``components`` / ``convention``) is applied here, once, before
        the requested window (``args`` -- index pairs for ``'slice'``/
        ``'readall'``, value pairs for ``'vslice'``) is resolved to an
        index range against the *placed* scale and sliced out by
        physical axis name; the result is wrapped directly -- unlike
        the mas path, this builds the final payload here rather than
        routing through :meth:`_payload` (this placement is already
        mode-specific end to end).
        """
        target = self._resolved_target
        data, raw_scales = self._read_raw_full(target)
        data, raw_scales = self._apply_order(data, raw_scales)
        name = self._name or target
        parts, remaining_scales, value_labels = self._split_components(
            data, raw_scales, name
        )
        axes_names = self._axes_for(parts[0].ndim)
        resolved_scales = self._resolve_raw_scales(
            remaining_scales, axes_names, parts[0].shape
        )
        unit = self._unit

        if not want_scales:
            # SCHEMA: "with scales=False a bare Array at the file's
            # native rank" -- no r/t/p placement/padding at all; window
            # by physical name against the axes' own (native) position.
            converted = self._convert_longlat_values(axes_names, resolved_scales)
            idx: list[Any] = [slice(None)] * parts[0].ndim
            points: dict[int, tuple[int, int, float, np.ndarray]] = {}
            for domain, window in zip(domains, args):
                pos = axes_names.index(domain.name)
                if window is None:
                    continue
                if routine_name == "vslice" and _is_point(window):
                    points[pos] = self._point_axis(converted[pos], window[0])
                elif routine_name == "vslice":
                    lo, hi = self._value_window_to_index(converted[pos], window)
                    idx[pos] = slice(lo, hi + 1)
                else:
                    idx[pos] = slice(window[0], window[1])
            windowed_native = self._collapse_points(
                [part[tuple(idx)] for part in parts], points
            )
            data_out = (
                windowed_native[0]
                if len(windowed_native) == 1
                else np.stack(windowed_native)
            )
            return Array(u.Quantity(data_out, unit) if unit else data_out)

        # _place_by_name's placement of the *scales* depends only on
        # resolved_scales/axes_names, identical for every part -- take
        # it once, from the first part, rather than recomputing (and
        # reassigning over) it on every iteration.
        placed_parts: list[np.ndarray] = []
        first_data3, placed_scales = _place_by_name(
            parts[0], resolved_scales, axes_names
        )
        placed_parts.append(first_data3)
        for part in parts[1:]:
            data3, _ = _place_by_name(part, resolved_scales, axes_names)
            placed_parts.append(data3)
        placed_parts, placed_scales = self._apply_convention(
            axes_names, placed_parts, placed_scales
        )
        idx = [slice(None), slice(None), slice(None)]
        points = {}
        for domain, window in zip(domains, args):
            pos = _AXES.index(domain.name)
            if window is None:
                idx[pos] = slice(None)
            elif routine_name == "vslice" and _is_point(window):
                points[pos] = self._point_axis(placed_scales[pos], window[0])
            elif routine_name == "vslice":
                lo, hi = self._value_window_to_index(placed_scales[pos], window)
                idx[pos] = slice(lo, hi + 1)
            else:
                idx[pos] = slice(window[0], window[1])
        windowed_parts = self._collapse_points(
            [part[tuple(idx)] for part in placed_parts], points
        )
        windowed_scales = [
            points[pos][3] if pos in points else np.asarray(scale)[bound]
            for pos, (scale, bound) in enumerate(zip(placed_scales, idx))
        ]
        values = (
            {name: (u.Quantity(windowed_parts[0], unit) if unit else windowed_parts[0])}
            if len(windowed_parts) == 1
            else {
                label: (u.Quantity(part, unit) if unit else part)
                for label, part in zip(value_labels, windowed_parts)
            }
        )
        try:
            return GridDataset(
                windowed_scales[0], windowed_scales[1], windowed_scales[2], values
            )
        except Exception as exc:  # noqa: BLE001 -- engine boundary
            raise EngineError(
                f"reader could not assemble a grid dataset from "
                f"{self._file.path}: {exc}"
            ) from exc

    def _read_raw_full(self, target: str) -> tuple[np.ndarray, list[np.ndarray | None]]:
        """The full target dataset, plus one per-axis scale (or
        ``None`` when the file attaches none), both in the file's own
        on-disk axis order."""
        path = self._file.path
        ext = os.path.splitext(str(path))[1].lower()
        if ext == ".h5":
            import h5py

            with h5py.File(path, "r") as f:
                dset = f[target]
                data = np.asarray(dset[...])
                scales: list[np.ndarray | None] = []
                for i in range(dset.ndim):
                    dim = dset.dims[i]
                    if len(dim) > 0:
                        scale_ds = next(iter(dim.values()))
                        scales.append(np.asarray(scale_ds[...], dtype=np.float64))
                    else:
                        scales.append(None)
            return data, scales
        try:
            out = psi_io.read_hdf_data(path, dataset_id=target, return_scales=True)
        except Exception as exc:  # noqa: BLE001 -- engine boundary
            raise EngineError(
                f"reader could not read {self._file.path}: {exc}"
            ) from exc
        data, *scale_arrays = out
        scales_h4: list[np.ndarray | None] = [np.asarray(s) for s in scale_arrays]
        if self._scales_mode == "attached" and len(scales_h4) > 1:
            lengths = [len(s) for s in scales_h4]
            if len(set(lengths)) != len(lengths):
                raise EngineError(
                    "reader: HDF4 scale association is ambiguous (two or "
                    "more axes share the same length) — set scales='index' "
                    "to bypass attached-scale matching"
                )
        return np.asarray(data), scales_h4

    def _apply_order(
        self, data: np.ndarray, scales: list[np.ndarray | None]
    ) -> tuple[np.ndarray, list[np.ndarray | None]]:
        """``order == 'C'`` reverses every axis (both ``data`` and the
        parallel ``scales`` list) so axis 0 becomes the *last* declared
        name; ``'F'`` (the default) leaves the on-disk order as-is."""
        if self._order == "C":
            return np.transpose(data), list(reversed(scales))
        return data, scales

    def _split_components(
        self, data: np.ndarray, scales: list[np.ndarray | None], name: str
    ) -> tuple[list[np.ndarray], list[np.ndarray | None], tuple[str, ...]]:
        """Strip the vector-``components`` axis (if any), returning one
        array per component, the coordinate-axis scales with the
        components axis removed, and the value-array key(s): a single
        ``("values",)`` alias when unsplit; the canonical
        :data:`~_pva.base.dataset.VECTOR_COMPONENTS` keys (a grid is
        'vector' iff its value-array key set is exactly those three
        names) when split exactly three ways; else
        ``f"{name}_{k}"`` for component index ``k`` in
        ``0 .. N-1`` (a 'multi' grid under ``name``'s own N-way split)."""
        if self._components == "none":
            return [data], scales, ("values",)
        axis = 0 if self._components == "first" else data.ndim - 1
        n = data.shape[axis]
        if n < 2:
            raise EngineError(
                f"reader: components={self._components!r} expects an axis "
                f"of length >= 2; got {n} on axis {axis}"
            )
        parts = [np.take(data, k, axis=axis) for k in range(n)]
        remaining = [s for i, s in enumerate(scales) if i != axis]
        labels = VECTOR_COMPONENTS if n == 3 else tuple(f"{name}_{k}" for k in range(n))
        return parts, remaining, labels

    def _resolve_raw_scales(
        self,
        scales: list[np.ndarray | None],
        axes_names: tuple[str, ...],
        shape: tuple[int, ...],
    ) -> list[np.ndarray]:
        """Resolve every named axis's coordinate array per
        ``scales_mode`` / ``scale_overrides`` (class docstring)."""
        overrides = self._scale_overrides or {}
        resolved: list[np.ndarray] = []
        for i, axis_name in enumerate(axes_names):
            override = overrides.get(axis_name)
            if override:
                resolved.append(self._read_1d_dataset(override))
                continue
            if self._scales_mode in ("index", "none"):
                resolved.append(np.arange(shape[i], dtype=np.float64))
                continue
            raw = scales[i] if i < len(scales) else None
            if raw is None:
                resolved.append(np.arange(shape[i], dtype=np.float64))
            else:
                resolved.append(np.asarray(raw, dtype=np.float64))
        return resolved

    def _read_1d_dataset(self, name: str) -> np.ndarray:
        """Read a named 1-D dataset from the file (a ``scale_overrides``
        entry)."""
        path = self._file.path
        ext = os.path.splitext(str(path))[1].lower()
        if ext == ".h5":
            import h5py

            with h5py.File(path, "r") as f:
                if name not in f:
                    raise EngineError(
                        f"reader: no dataset {name!r} to use as a scale override"
                    )
                return np.asarray(f[name][...], dtype=np.float64)
        try:
            data = psi_io.read_hdf_data(path, dataset_id=name, return_scales=False)
        except Exception as exc:  # noqa: BLE001 -- engine boundary
            raise EngineError(
                f"reader: cannot read scale override dataset {name!r}: {exc}"
            ) from exc
        return np.asarray(data, dtype=np.float64)

    def _apply_convention(
        self,
        axes_names: tuple[str, ...],
        parts: list[np.ndarray],
        scales3: list[Any],
    ) -> tuple[list[np.ndarray], list[Any]]:
        """``convention == 'longlat'``: convert the placed ``t``/``p``
        scales from degrees latitude/longitude to native radians
        (:meth:`_convert_longlat_values`), sorting each converted axis
        ascending -- flipping the matching (physical) axis of every
        ``parts`` entry to match -- when it comes out descending.
        ``'psi'`` is a no-op (returns its inputs unchanged)."""
        if self._convention != "longlat":
            return parts, scales3
        converted = self._convert_longlat_values(_AXES, scales3)
        out_parts = list(parts)
        for axis_index, axis_name in enumerate(_AXES):
            if axis_name not in axes_names or axis_name not in ("t", "p"):
                continue
            values = np.asarray(converted[axis_index], dtype=np.float64)
            if values.size > 1 and values[0] > values[-1]:
                converted[axis_index] = values[::-1]
                out_parts = [
                    np.flip(part, axis=axis_index).copy() for part in out_parts
                ]
        return out_parts, converted

    def _call_interpolate(self, kwargs: dict[str, Any]) -> Array:
        """Point interpolation via psi_io's windowed interpolator (mas
        mode's PsiData path and the raw path's default psi_io backend
        alike require three real scales — a rank-3 dataset)."""
        unknown = set(kwargs) - {"points"}
        if unknown:
            raise EngineError(
                f"reader routine 'interpolate': unknown parameters {sorted(unknown)}"
            )
        points = kwargs.get("points")
        if points is None:
            raise EngineError(
                "reader routine 'interpolate' requires a (3, N) 'points' array"
            )
        if isinstance(points, u.Quantity):
            points = points.value
        arr = np.asarray(points, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != 3:
            raise EngineError(
                f"interpolation points must have shape (3, N); got {arr.shape}"
            )
        domains = self.axis_domains()
        if len(domains) != 3:
            raise EngineError(
                "interpolate requires a rank-3 dataset; "
                f"{self._file.path} has rank {len(domains)}"
            )
        try:
            values = psi_io.interpolate_positions_from_hdf(
                self._file.path,
                arr[0],
                arr[1],
                arr[2],
                dataset_id=self._resolved_target,
            )
        except Exception as exc:  # noqa: BLE001 -- engine boundary
            raise EngineError(
                f"reader interpolate failed on {self._file.path}: {exc}"
            ) from exc
        values = np.asarray(values)
        if self._mode == "mas":
            try:
                native_unit = self._mas_reader().unit
            except EngineError:
                native_unit = None
            if native_unit is not None:
                return Array(u.Quantity(values, native_unit))
        elif self._unit is not None:
            return Array(u.Quantity(values, self._unit))
        return Array(values)

    def _payload(
        self,
        data: Any,
        scale_arrays: list[Any] | None,
        name: str,
        names: tuple[str, ...] | None,
    ) -> GridDataset | Array:
        """Wrap a mas-mode read result per the ``scales`` option,
        placing axes by PsiData scale name (:func:`_place_by_name`).
        Raw mode builds its own payload directly (:meth:`_call_raw`)."""
        if scale_arrays is None:
            return Array(data)
        # _place_by_name's own EngineError (an unknown/duplicate scale
        # name) propagates unguarded -- only GridDataset's construction
        # below needs wrapping.
        data3, scales = _place_by_name(data, scale_arrays, names)
        try:
            return GridDataset(scales[0], scales[1], scales[2], {name: data3})
        except Exception as exc:  # noqa: BLE001 -- engine boundary
            raise EngineError(
                f"reader could not assemble a grid dataset from "
                f"{self._file.path}: {exc}"
            ) from exc

    # -- internals ---------------------------------------------------------

    def _metadata(self) -> list[Any]:
        """The file's dataset metadata, read lazily and cached."""
        if self._meta is None:
            try:
                self._meta = list(psi_io.read_hdf_meta(self._file.path))
            except Exception as exc:  # noqa: BLE001 -- engine boundary
                raise EngineError(
                    f"cannot read metadata from {self._file.path}: {exc}"
                ) from exc
            if not self._meta:
                raise EngineError(f"{self._file.path} contains no datasets")
        return self._meta

    def _dataset_meta(self, target: str | None) -> Any:
        """The metadata entry for ``target`` (None → the default dataset)."""
        meta = self._metadata()
        if target is None:
            for preferred in ("Data", "Data-Set-2"):
                for m in meta:
                    if m.name == preferred:
                        return m
            return meta[0]
        for m in meta:
            if m.name == target:
                return m
        raise EngineError(
            f"{self._file.path} has no dataset {target!r}; datasets are "
            f"{self.dataset_names()}"
        )

    def _mas_reader(self) -> Any:
        """The lazy PsiData reader for the resolved target/overrides,
        built once (by :meth:`build`) and cached in ``self._reader``.

        A custom model's :class:`~psi_io.mhd_io.MetaDataWarning`\\ s are
        suppressed (R14): a custom file is expected to need its full
        metadata supplied by hand, so psi_io's "inferred instead of
        declared" warnings are just noise for this model.
        """
        if self._reader is None:
            kwargs: dict[str, Any] = {
                "model": self._model,
                "cache": None,
                "dataset_id": self._resolved_target,
            }
            if self._unit is not None:
                kwargs["unit"] = self._unit
            if self._mesh is not None:
                kwargs["mesh"] = self._mesh
            if self._name is not None:
                kwargs["name"] = self._name
            if self._scalar is not None:
                kwargs["scalar"] = self._scalar
            if self._order is not None:
                kwargs["order"] = self._order
            if self._axes is not None:
                kwargs["scales"] = self._axes
            try:
                if self._model == "custom":
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", category=MetaDataWarning)
                        self._reader = PsiData(self._file.path, **kwargs)
                else:
                    self._reader = PsiData(self._file.path, **kwargs)
            except Exception as exc:  # noqa: BLE001 -- engine boundary
                raise EngineError(self._mas_open_error(exc)) from exc
        return self._reader

    def _mas_open_error(self, exc: Exception) -> str:
        """A model-aware message for a failed :class:`psi_io.PsiData`
        open -- the raw psi_io message ("Missing or incompatible
        metadata") is not actionable in the terminal pane on its own.

        - ``mas``/``pot3d`` with no ``name`` override: the file name
          could not be parsed for a variable -- point at the Variable
          dropdown.
        - ``custom``: nothing is inferred; list the required metadata.
        - otherwise (an override was given but PsiData still refused
          it): the plain "cannot open as <MODEL> data" wording.
        """
        if self._model in ("mas", "pot3d") and self._name is None:
            stem = os.path.splitext(os.path.basename(self._file.path))[0]
            return (
                f"cannot infer the variable from the file name {stem!r} — "
                f"choose one in the Variable dropdown (model {self._model}): "
                f"{exc}"
            )
        if self._model == "custom":
            return (
                "custom model: Variable Name, Mesh Staggering, Scalar, "
                "Array Order and Scale Names are required unless the file "
                f"stores them as attributes: {exc}"
            )
        return f"cannot open {self._file.path} as {self._model.upper()} data: {exc}"

    def __repr__(self) -> str:
        return (
            f"<ReaderEngine mode={self._mode!r} file={self._file.path!r} "
            f"target={self._target!r} built={self._built}>"
        )
