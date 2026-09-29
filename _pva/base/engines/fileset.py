"""The FileSet engine: a directory-backed reader handle over several
on-disk sequences of one or more quantities (SCHEMA, "directory
sets").

A directory-set reader (``base/nodes/readers.py``'s directory group)
does not read one file -- it names a *pattern* of files under a
directory, one quantity per addressable dot on the node card, one file
per sequence number per quantity.  :class:`FileSetEngine` is the
engine handle a Read/Tracer node receives on the wire (``generator
(reader)`` -- same currency/subtype as a single-file
:class:`~_pva.base.engines.reader.ReaderEngine`, so it is a drop-in
alternative there): it scans the directory once at :meth:`build`,
resolves the requested quantity (:meth:`resolve_quantity`, driven by
the consuming port's ``Port.component``), and lazily opens/caches one
:class:`ReaderEngine` per ``(quantity, sequence)`` pair actually
touched (an LRU of ``cache_size`` entries -- a fileset with three
quantities × many sequences would otherwise never release file
handles).

:func:`scan_directory` is the **one** seam that matches on-disk
filenames (via :func:`~_pva.base.patterns.pattern_regex`) -- psi_io's
own filename parsers are never used here (they assume a fixed,
known-quantity vocabulary and reject a custom prefix/separator).

:func:`blend` implements Read's ``time_interp`` (nearest | linear)
temporal interpolation between the two sequences a
`~_pva.base.timeaxis.TimeAxis.neighbors` lookup brackets a requested
time with -- one branch per payload family (`GridDataset` / `Array` /
`StackDataset`), each requiring the two payloads to already agree in
shape/scale (an ``EngineError`` names the mismatch, never a silent
best-effort blend).
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from ..dataset import GridDataset, StackDataset
from ..errors import EngineError, ValidationError
from ..patterns import pattern_regex, pattern_var_regex
from ..primitives import Array, FileRef
from ..quantity import to_unit
from ..registries import register_engine
from ..summary import ComponentSummary, PayloadSummary
from ..timeaxis import TimeAxis, TimeSpec, from_spec, parse_dump_listing
from .abc import Engine

__all__ = [
    "DirectorySpec",
    "QuantityView",
    "FileSetEngine",
    "scan_directory",
    "scan_quantities",
    "blend",
]


def scan_directory(
    directory: str, pattern: str, quantities: Sequence[str]
) -> dict[str, dict[int, str]]:
    """Scan ``directory`` for each of ``quantities``' files under
    ``pattern`` (module docstring: the one filename-matching seam,
    ``os.scandir`` + :func:`~_pva.base.patterns.pattern_regex`).

    Returns
    -------
    dict of str to dict of int to str
        ``{quantity: {sequence: absolute path}}``; a quantity with no
        matches on disk still has an entry (an empty inner dict) --
        the caller decides whether that is an error.

    Raises
    ------
    EngineError
        If ``directory`` cannot be listed.
    """
    out: dict[str, dict[int, str]] = {q: {} for q in quantities}
    try:
        entries = list(os.scandir(directory))
    except OSError as exc:
        raise EngineError(f"fileset: cannot scan directory {directory!r}: {exc}") from exc
    for q in quantities:
        regex = pattern_regex(pattern, q)
        for entry in entries:
            if not entry.is_file():
                continue
            match = regex.match(entry.name)
            if match is None:
                continue
            out[q][int(match.group("seq"))] = entry.path
    return out


def scan_quantities(directory: str, pattern: str) -> tuple[str, ...]:
    """Discover which quantity names exist on disk under ``directory``
    for ``pattern`` (SCHEMA, "directory sets" -- the Quantities
    dropdown's source data): sorted, unique ``var`` captures
    (:func:`~_pva.base.patterns.pattern_var_regex`) over every regular
    file directly in ``directory`` -- subdirectories are never
    descended into.

    Never raises: a blank or non-existent ``directory``, a blank or
    invalid ``pattern``, or an unreadable directory all quietly yield
    ``()`` -- this is UI-refresh plumbing (:meth:`_pva.base.nodes.
    readers._FileSourceMixin._on_file_source_change`/``refresh_domains``),
    not evaluation, so a typo mid-edit must never raise.
    """
    if not directory or not os.path.isdir(directory):
        return ()
    if not pattern:
        return ()
    try:
        regex = pattern_var_regex(pattern)
    except ValidationError:
        return ()
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return ()
    found: set[str] = set()
    for entry in entries:
        if not entry.is_file():
            continue
        match = regex.match(entry.name)
        if match is not None:
            found.add(match.group("var"))
    return tuple(sorted(found))


def _blend_grid(a: GridDataset, b: GridDataset, w: float) -> GridDataset:
    for name, sa, sb in zip(("r", "t", "p"), a.scales, b.scales):
        try:
            sb_conv = to_unit(sb, sa.unit)
        except ValidationError as exc:
            raise EngineError(
                f"fileset: blend {name} scale mismatch across time steps: {exc}"
            ) from exc
        if sa.shape != sb_conv.shape or not np.array_equal(sa.value, sb_conv.value):
            raise EngineError(
                f"fileset: blend requires identical {name} scales across the "
                "two time steps"
            )
    if set(a.values) != set(b.values):
        raise EngineError(
            "fileset: blend requires matching value arrays across the two "
            "time steps"
        )
    values = {}
    for key, va in a.values.items():
        vb = to_unit(b.values[key], va.unit)
        values[key] = va * (1 - w) + vb * w
    return GridDataset(a.r, a.t, a.p, values)


def _blend_stack(a: StackDataset, b: StackDataset, w: float) -> StackDataset:
    if a.shape != b.shape:
        raise EngineError(
            "fileset: blend requires matching point counts across the two "
            f"time steps; got {a.shape} and {b.shape}"
        )
    if set(a.values) != set(b.values):
        raise EngineError(
            "fileset: blend requires matching value arrays across the two "
            "time steps"
        )
    values = {}
    for key, va in a.values.items():
        vb = to_unit(b.values[key], va.unit)
        values[key] = va * (1 - w) + vb * w
    return a._with_fields(a.r, a.t, a.p, values, time=a.time)


def _blend_array(a: Array, b: Array, w: float) -> Array:
    if a.shape != b.shape:
        raise EngineError(
            "fileset: blend requires matching array shapes across the two "
            "time steps"
        )
    vb = to_unit(b.quantity, a.quantity.unit)
    return Array(a.quantity * (1 - w) + vb * w)


def blend(a: object, b: object, w: float, *, mode: str = "linear") -> object:
    """Blend two same-shaped materializations of neighboring time
    steps per Read's ``time_interp`` (module docstring).

    Parameters
    ----------
    a, b : GridDataset, Array, or StackDataset (including subclasses)
        The two payloads bracketing the requested time --
        ``TimeAxis.neighbors``'s ``seq_lo``/``seq_hi`` materializations.
    w : float
        The interpolation weight (0 at ``a``, 1 at ``b``).
    mode : {'nearest', 'linear'}
        ``'nearest'`` returns ``a`` unchanged for ``w <= 0.5``, else
        ``b``; ``'linear'`` blends value arrays linearly (a
        `StackDataset`'s point arrays are taken from ``a`` unchanged
        via ``_with_fields`` -- only its value arrays interpolate).

    Raises
    ------
    EngineError
        On an unknown ``mode``, mismatched payload types, or (linear)
        incompatible/mismatched scales, shapes, or value-array names.
    """
    if mode == "nearest":
        return a if w <= 0.5 else b
    if mode != "linear":
        raise EngineError(f"fileset: unknown time_interp {mode!r}")
    if isinstance(a, GridDataset) and isinstance(b, GridDataset):
        return _blend_grid(a, b, w)
    if isinstance(a, StackDataset) and isinstance(b, StackDataset):
        return _blend_stack(a, b, w)
    if isinstance(a, Array) and isinstance(b, Array):
        return _blend_array(a, b, w)
    raise EngineError(
        f"fileset: cannot blend {type(a).__name__} and {type(b).__name__} "
        "payloads"
    )


@dataclass(frozen=True)
class DirectorySpec:
    """A directory-set reader's identity: the scanned directory, the
    filename pattern, the addressable quantities, the sequence axis
    origin, and the time-axis spec (SCHEMA, "directory sets").

    Parameters
    ----------
    directory : str
        The scanned directory's path.
    pattern : str
        The filename pattern (:mod:`~_pva.base.patterns`).
    quantities : tuple of str
        The addressable quantity names -- one component dot per entry
        on the node card.
    first_sequence : int
        The sequence number the time axis anchors to (ignored in table
        ``sequence_scale`` mode).
    time : TimeSpec
        The sequence -> time axis parameters.
    """

    directory: str
    pattern: str
    quantities: tuple[str, ...]
    first_sequence: int
    time: TimeSpec


@dataclass(frozen=True)
class QuantityView:
    """A resolved-quantity read surface over one :class:`FileSetEngine`
    -- **not** an `~_pva.base.engines.abc.Engine` itself: once a
    consumer has resolved which quantity it wants
    (:meth:`FileSetEngine.resolve_quantity`), every further read needs
    only a sequence number, so this thin wrapper spares the caller from
    repeating the quantity name on each call."""

    engine: FileSetEngine
    quantity: str

    @property
    def sequences(self) -> tuple[int, ...]:
        """The fileset's on-disk sequence numbers, ascending."""
        return self.engine.sequences

    @property
    def time_axis(self) -> TimeAxis:
        """The fileset's resolved sequence -> time axis."""
        return self.engine.time_axis

    def reader(self, sequence: int) -> Engine:
        """The built per-file engine for this quantity at ``sequence``
        (cached; see :meth:`FileSetEngine.reader`) -- a
        :class:`~_pva.base.engines.reader.ReaderEngine` for the HDF-
        backed forms, or a :class:`~_pva.base.engines.table.
        TableEngine`/:class:`~_pva.base.engines.geometry_file.
        GeometryEngine` for the Table/Geometry readers."""
        return self.engine.reader(self.quantity, sequence)

    def dataset_names(self) -> tuple[str, ...]:
        """This quantity's dataset ids (from its first sequence)."""
        return self.reader(self.sequences[0]).dataset_names()

    def axis_domains(self, target: str | None = None, *, remesh: bool = False):
        """This quantity's axis domains (from its first sequence)."""
        return self.reader(self.sequences[0]).axis_domains(target, remesh=remesh)

    @property
    def mode(self) -> str:
        """This quantity's reader mode (from its first sequence)."""
        return self.reader(self.sequences[0]).mode

    @property
    def model(self) -> str:
        """This quantity's PsiData model (from its first sequence)."""
        return self.reader(self.sequences[0]).model


@register_engine("fileset")
class FileSetEngine(Engine):
    """A directory-backed reader handle over several on-disk sequences
    of one or more quantities (module docstring).

    Parameters
    ----------
    spec : DirectorySpec
        The scanned directory / pattern / quantities / time-axis
        identity.
    reader_factory : callable
        ``(FileRef, quantity_name) -> Engine`` -- builds the
        per-(quantity, sequence) reader the directory-set reader node
        would have built for a single file (``base/nodes/readers.py``'s
        directory group binds ``name=quantity`` for the mas/pot3d
        forms so psi_io reads exactly that variable off each file).  A
        :class:`~_pva.base.engines.reader.ReaderEngine` for the HDF-
        backed forms, or a :class:`~_pva.base.engines.table.
        TableEngine`/:class:`~_pva.base.engines.geometry_file.
        GeometryEngine` for the Table/Geometry readers, whose factory
        ignores ``quantity_name`` beyond picking which file it names.
    cache_size : int, optional
        The maximum number of built :class:`ReaderEngine`\\ s kept open
        at once (LRU eviction disposes the oldest).  Default 4.

    Raises
    ------
    EngineError
        At :meth:`build`: the directory does not exist, a configured
        quantity matches no files, or no sequence number is common to
        every quantity.
    """

    __slots__ = (
        "_spec",
        "_reader_factory",
        "_cache_size",
        "_paths",
        "_sequences",
        "_time_axis",
        "_cache",
    )

    subtype: ClassVar[str] = "reader"

    def __init__(
        self,
        spec: DirectorySpec,
        *,
        reader_factory: Callable[[FileRef, str], Engine],
        cache_size: int = 4,
    ) -> None:
        super().__init__()
        self._spec = spec
        self._reader_factory = reader_factory
        self._cache_size = cache_size
        self._paths: dict[str, dict[int, str]] = {}
        self._sequences: tuple[int, ...] = ()
        self._time_axis: TimeAxis | None = None
        self._cache: OrderedDict[tuple[str, int], Engine] = OrderedDict()

    # -- identity ------------------------------------------------------------

    @property
    def spec(self) -> DirectorySpec:
        """This handle's :class:`DirectorySpec`."""
        return self._spec

    # -- lifecycle -------------------------------------------------------

    def build(self) -> None:
        """Scan the directory and resolve the time axis.

        No per-quantity :class:`ReaderEngine` is opened here (that
        stays lazy, per :meth:`reader`) -- only the directory listing
        and (table mode) the dump-listing file are read.

        Raises
        ------
        EngineError
            See the class docstring.
        """
        if self._built:
            return
        spec = self._spec
        if not spec.quantities:
            raise EngineError("fileset: at least one quantity is required")
        if not os.path.isdir(spec.directory):
            raise EngineError(f"fileset: directory not found: {spec.directory}")
        found = scan_directory(spec.directory, spec.pattern, spec.quantities)
        for q in spec.quantities:
            if not found[q]:
                raise EngineError(
                    f"fileset: quantity {q!r} matched no files under "
                    f"{spec.directory!r} (pattern {spec.pattern!r})"
                )
        common = set(found[spec.quantities[0]])
        for q in spec.quantities[1:]:
            common &= set(found[q])
        if not common:
            raise EngineError(
                f"fileset: no sequence number is present for every quantity "
                f"{spec.quantities!r}"
            )
        self._paths = found
        self._sequences = tuple(sorted(common))
        table = None
        if spec.time.scale == "table":
            if not spec.time.table_path:
                raise EngineError(
                    "fileset: table sequence_scale requires a table_path"
                )
            try:
                with open(spec.time.table_path, encoding="utf-8") as fh:
                    text = fh.read()
            except OSError as exc:
                raise EngineError(
                    f"fileset: cannot read table_path {spec.time.table_path!r}: {exc}"
                ) from exc
            table = parse_dump_listing(text)
        self._time_axis = from_spec(
            spec.time, self._sequences, spec.first_sequence, table=table
        )
        self._built = True

    def dispose(self) -> None:
        """Dispose every cached per-(quantity, sequence) reader.  Safe
        to call twice."""
        for engine in self._cache.values():
            engine.dispose()
        self._cache.clear()
        self._paths = {}
        self._sequences = ()
        self._time_axis = None
        self._built = False

    # -- structure -------------------------------------------------------

    @property
    def sequences(self) -> tuple[int, ...]:
        """The on-disk sequence numbers common to every quantity,
        ascending."""
        if not self._built:
            self.build()
        return self._sequences

    @property
    def n_sequences(self) -> int:
        """The number of sequences (:attr:`sequences`)."""
        return len(self.sequences)

    @property
    def time_axis(self) -> TimeAxis:
        """The resolved sequence -> time axis."""
        if not self._built:
            self.build()
        assert self._time_axis is not None
        return self._time_axis

    def path_for(self, quantity: str, sequence: int) -> str:
        """The on-disk path for ``quantity`` at ``sequence``.

        Raises
        ------
        EngineError
            If no file was found for that pair.
        """
        if not self._built:
            self.build()
        try:
            return self._paths[quantity][sequence]
        except KeyError:
            raise EngineError(
                f"fileset: no file for quantity {quantity!r} sequence {sequence}"
            ) from None

    def reader(self, quantity: str, sequence: int) -> Engine:
        """The built per-file engine for ``quantity`` at ``sequence``
        (class docstring: a :class:`~_pva.base.engines.reader.
        ReaderEngine`, or a :class:`~_pva.base.engines.table.
        TableEngine`/:class:`~_pva.base.engines.geometry_file.
        GeometryEngine`) -- cached (an ``OrderedDict`` LRU of at most
        ``cache_size`` entries; an evicted engine is disposed)."""
        if not self._built:
            self.build()
        key = (quantity, sequence)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        engine = self._reader_factory(FileRef(self.path_for(quantity, sequence)), quantity)
        engine.build()
        self._cache[key] = engine
        if len(self._cache) > self._cache_size:
            _, evicted = self._cache.popitem(last=False)
            evicted.dispose()
        return engine

    def resolve_quantity(self, component: str | None) -> str:
        """Resolve a consuming port's ``Port.component`` to one of this
        fileset's quantities.

        Parameters
        ----------
        component : str or None
            The port's selected component (a quantity drag sets
            ``port.component`` -- SCHEMA, Rule 3); ``None``
            when unaddressed.

        Returns
        -------
        str
            ``component`` itself when given (validated); the sole
            quantity when ``component`` is ``None`` and exactly one is
            configured.

        Raises
        ------
        EngineError
            ``component`` names an unknown quantity, or is ``None``
            while more than one quantity is configured (message: to
            connect one quantity dot).
        """
        quantities = self._spec.quantities
        if component is not None:
            if component not in quantities:
                raise EngineError(
                    f"fileset: unknown quantity {component!r}; expected one "
                    f"of {quantities!r}"
                )
            return component
        if len(quantities) == 1:
            return quantities[0]
        raise EngineError(
            "fileset: connect one quantity dot -- more than one quantity is "
            f"available ({quantities!r})"
        )

    def sub(self, quantity: str) -> QuantityView:
        """A :class:`QuantityView` bound to ``quantity`` (validated).

        Raises
        ------
        EngineError
            If ``quantity`` is not one of this fileset's quantities.
        """
        if quantity not in self._spec.quantities:
            raise EngineError(
                f"fileset: unknown quantity {quantity!r}; expected one of "
                f"{self._spec.quantities!r}"
            )
        return QuantityView(self, quantity)

    def probe(self, component: str | None = None) -> Engine:
        """The built per-file engine for one resolved quantity's first
        sequence -- lets a consumer (:class:`~_pva.base.engines.
        vector_field.VectorFieldEngine`, :class:`~_pva.base.nodes.
        generators.TracerNode`, a Table/Geometry reader node's own
        domain refresh)
        test the per-file engine's actual type once, instead of
        assuming every fileset wraps a grid
        :class:`~_pva.base.engines.reader.ReaderEngine` and hitting an
        ``AttributeError`` deep inside a grid-only call.

        Parameters
        ----------
        component : str or None
            A consuming port's ``Port.component`` (:meth:`resolve_quantity`).
            ``None`` while more than one quantity is configured falls
            back to the first configured quantity (a representative
            preview, not an address) rather than raising -- a reader
            node's own domain refresh has no port to address by.
        """
        try:
            quantity = self.resolve_quantity(component)
        except EngineError:
            quantity = self._spec.quantities[0]
        return self.sub(quantity).reader(self.sequences[0])

    # -- generic reader-interface delegation (undetermined quantity) -----

    def dataset_names(self) -> tuple[str, ...]:
        """The first configured quantity's dataset ids (interface
        refresh before a quantity is resolved -- SCHEMA)."""
        return self.sub(self._spec.quantities[0]).dataset_names()

    def axis_domains(self, target: str | None = None, *, remesh: bool = False):
        """The first configured quantity's axis domains (see
        :meth:`dataset_names`)."""
        return self.sub(self._spec.quantities[0]).axis_domains(target, remesh=remesh)

    @property
    def mode(self) -> str:
        """The first configured quantity's reader mode."""
        return self.sub(self._spec.quantities[0]).mode

    @property
    def model(self) -> str:
        """The first configured quantity's PsiData model."""
        return self.sub(self._spec.quantities[0]).model

    # -- materialization ---------------------------------------------------

    def call(self, routine_name: str, *, quantity: str, sequence: int, **kwargs: Any):
        """Materialize through ``quantity``'s reader at ``sequence``
        (the ``Engine.call`` ABC entry; a Read/Tracer node instead
        calls :meth:`reader`/:meth:`sub` directly wherever it already
        knows which sequence(s) it needs, e.g. to blend two
        neighbors -- this is the one-shot convenience)."""
        return self.reader(quantity, sequence).call(routine_name, **kwargs)

    # -- description -------------------------------------------------------

    def summary(self) -> PayloadSummary | None:
        """One component dot per quantity (SCHEMA, "directory sets"):
        ``None`` before :meth:`build` (nothing scanned yet)."""
        if not self._built:
            return None
        quantities = self._spec.quantities
        n = self.n_sequences
        components = tuple(
            ComponentSummary(
                name=q,
                role="file",
                shape=(n,),
                dtype="path",
                unit="",
                caption=self._spec.pattern.replace("{var}", q),
            )
            for q in quantities
        )
        return PayloadSummary(
            kind="fileset",
            caption=f"files · {n} steps · {len(quantities)} quantities",
            components=components,
        )
