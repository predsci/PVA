"""Materializer nodes: the function nodes that pull data out of
Generators.

SCHEMA (Materializers): every generator class has a family of
materializer node types — ordinary nodes whose input port(s) require
that generator's handle and whose output is a plain ``dataset`` /
``primitive`` payload.  They replace the former ACTION-button routines:
materialization is just evaluation, so upstream changes (a repointed
file, an edited read configuration, a changed mapfl param) rerun the
downstream materializers through the standard dirty/demand cycle.

Read (``[reader: generator(reader), lps?] -> dataset(grid) |
primitive(array) | dataset(stack)``)
    One node replaces the four former Reader materializers (Read All /
    Slice (Index) / Slice (Value) / Interpolate): a ``method`` CHOICE
    (``index`` / ``value`` / ``points`` / ``all``) picks the routine,
    and only that method's own window parameters are visible/forwarded
    -- see :class:`ReadNode`'s own docstring for the full contract
    (remesh visibility, the raw-mode unit degradation, the Table-only
    ``method='all'`` restriction).

Tracer materializers (``[tracer: generator(tracer), lps?] ->
dataset(stack)``)
    - **Trace Forward** / **Trace Backward** / **Trace Forward &
      Backward** — one trace per launch point, yielding a `FieldLines`
      stack.  ``lps`` optionally supplies explicit launch points (a
      bare ``(3, N)`` array, any point stack — picked points,
      field-line endpoints — or a grid, meshgridded and raveled to its
      full point lattice); when
      unconnected, a deterministic Fibonacci lattice is generated from
      the ``n`` / ``r`` parameters (which the port shadows).
    - **Trace Multi Domain** — ``[cor, hel: generator(tracer), lps?]``:
      inter-domain tracing over **two wired Tracer generators** (one
      per domain), joined at ``r_interface``
      (:func:`~_pva.base.engines.tracer.trace_multi_domain`).  Each
      domain's field files and mapfl params live on its own Tracer;
      this node holds only the coordination params and borrows the
      subprocesses of its inputs.

Spacecraft Read (``[sc: generator(spacecraft)] -> dataset(stack)``)
    The merged Spacecraft materializer (replacing the former
    per-purpose Fetch Ephemeris / Fetch In Situ Data pair): reads
    whichever dot the ``sc`` port's ``Port.component`` addresses --
    the ``ephemeris`` dot (points + time only), one quantity dot
    (points + that quantity + time), or (unconnected) everything the
    generator carries.  ``time_mode`` (``all`` / ``instant`` / ``window``)
    narrows *within* the generator's own already-sampled rows (SCHEMA:
    the generator's time definition selects which hourly rows exist
    at all; this node never resamples).  The engine's own row-selection
    warnings (snapped/dropped/collapsed times) and clamp warnings
    surface as ``last_warnings`` on the node after each read.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, ClassVar

import astropy.units as u
import numpy as np

from ..dataset import FieldLines, StackDataset
from ..engines.vector_field import VectorFieldEngine
from ..engines.fileset import FileSetEngine, blend
from ..engines.geometry_file import GeometryEngine
from ..engines.reader import AxisDomain, ReaderEngine
from ..engines.spacecraft import SpacecraftEngine
from ..engines.table import TableEngine
from ..engines.tracer import (
    TraceBundle,
    TracerEngine,
    bundle_lengths,
    fieldline_polarity,
    trace_multi_domain,
)
from ..errors import EvaluationError
from ..geometry import points_from_payload
from ..params import ParamKind, Parameter, ParameterSet
from ..primitives import Array, iso_from_mjd, mjd_from_iso
from ..registries import register_node
from ..settings import get_settings
from ..timeaxis import TimeAxis
from .abc import Kind, MaterializerNode, Port

__all__ = [
    "ReadNode",
    "TraceForwardNode",
    "TraceBackwardNode",
    "TraceBothNode",
    "TraceMultiDomainNode",
    "SpacecraftReadNode",
]


#: Per-axis vslice unit choices -- the first entry is each window's
#: default unit: native R_sun for ``r``, degrees for the angles
#: (degrees are the app-wide angle default; the bounds conversions
#: in :meth:`ReadNode._refresh_axis_params` convert the native-radian
#: domains onto whatever unit is current).
_AXIS_UNITS: dict[str, tuple[str, ...]] = {
    "r": ("R_sun", "AU", "km"),
    "t": ("deg", "rad"),
    "p": ("deg", "rad"),
}

_AXIS_LABELS: dict[str, str] = {"r": "r", "t": "theta", "p": "phi"}

#: The ``atol`` param's default -- and its blank fallback in
#: :meth:`_TraceLaunchMixin._line_values` (an ``OptionalSpinBox`` can
#: commit ``None`` even on a param with a numeric default, so the
#: fallback must not assume the value is set; same idiom as
#: ``mesh_filters._MeshFilterBase._float``).
_POLARITY_ATOL: float = 1e-2


#: Backward-compatible alias -- the launch-points payload coercion now
#: lives in ``base/geometry.py`` as `points_from_payload` (shared with
#: the Shapes constructors' position ports, ``nodes/shapes.py``); kept
#: here under its original name so every existing caller/import keeps
#: working unchanged.
launch_points_from = points_from_payload


# ---------------------------------------------------------------------------
# Read (reader/table generator materializer)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Upstream:
    """The last successful :meth:`ReadNode.refresh_domains` pass's
    upstream shape (extends the ``(mode, rank,
    sequences)`` triple with ``kind``): ``mode``/``rank`` come from a
    generic :meth:`~_pva.base.engines.reader.ReaderEngine.axis_domains`
    probe (a bare :class:`ReaderEngine`, or -- unresolved-quantity -- a
    :class:`~_pva.base.engines.fileset.FileSetEngine`/
    :class:`~_pva.base.engines.vector_field.VectorFieldEngine`'s own delegated
    probe); ``sequences`` is the wired fileset's/vector field's shared
    on-disk sequence numbers, or ``None`` off a plain single-file
    reader (or an all-static vector field); ``kind`` is ``'reader'`` |
    ``'fileset'`` | ``'vector_field'`` (a table or geometry reader never
    reaches here -- :meth:`refresh_domains` resets ``_upstream`` to
    ``None`` for either) -- except a *directory-set* Table/Geometry
    reader, which reaches here as ``mode='stack'``, ``rank=None``,
    ``kind='fileset'`` (a stack fileset: no axis domains at all, only a
    shared sequence axis; :meth:`ReadNode._mas3` excludes it since its
    ``mode`` is never ``'mas'``).
    Gates ``remesh``'s visibility (:meth:`ReadNode._mas3`): hidden
    for a vector field, whose per-call remesh is always forced True."""

    mode: str
    rank: int | None
    sequences: tuple[int, ...] | None = None
    kind: str = "reader"


@register_node(
    family="materializers",
    icon="mdi.database-arrow-down",
    menu_path=("Generators", "Reader"),
    name="Read",
)
class ReadNode(MaterializerNode):
    """``[reader: generator(reader), lps?] -> dataset(grid) |
    primitive(array) | dataset(stack)`` -- replaces the four former
    Reader materializers (Read All / Slice (Index) / Slice (Value) /
    Interpolate) with one ``method`` CHOICE:

    - ``'all'`` (the default) -- the full array, no windowing.
    - ``'index'`` -- per-axis inclusive index windows (``r_index`` /
      ``t_index`` / ``p_index``); bounded to the domain's index range,
      and reset when a stale value falls outside it.
    - ``'value'`` -- per-axis inclusive value windows (``r`` / ``t`` /
      ``p``; unit-bearing, converted to the file's native scale units
      on the mas path, degraded to bare floats on the raw path, which
      carries no unit metadata). Advisory only: the domain refresh
      shows the file's range as the editor's placeholder but sets no
      hard bounds, and a window beyond that range is left as set --
      the reader clips it to the grid at read time rather than
      blanking the parameter.
    - ``'points'`` -- sample the reader at arbitrary points (``lps``);
      output is a ``dataset(stack)`` of the points with the sampled
      values attached (``scales`` does not apply and is hidden).

    ``remesh`` resolves mas mesh staggering for this call only (engine
    identity is unaffected -- SCHEMA, "Generators > Reader"); it is
    visible only while the wired reader is a rank-3 mas engine
    (:meth:`_mas3`, tracked via :meth:`on_input_kinds` and refreshed
    each :meth:`refresh_domains` pass) and is otherwise stripped from
    the forwarded call.  A :class:`~_pva.base.engines.table.
    TableEngine` or :class:`~_pva.base.engines.geometry_file.
    GeometryEngine` reader accepts ``method='all'`` only (neither
    carries windowing) -- any other method raises. :meth:`output_kind`
    cannot yet distinguish a Table/Geometry reader from an HDF one
    ahead of evaluation (the wired ``reader`` port's `Kind` is the same
    ``generator(reader)`` for every reader type), so it keeps reporting
    ``dataset(grid)`` for ``method='all'`` regardless of the connected
    engine; :meth:`output_kinds` already lists ``dataset(stack)`` for
    Rule 1 matching, and the actual evaluated payload is the correct
    stack (or field lines).

    Directory sets: a wired
    :class:`~_pva.base.engines.fileset.FileSetEngine` resolves which
    quantity to read from the ``reader`` port's ``Port.component`` (a
    quantity drag, or the sole quantity when only one is configured --
    :meth:`~_pva.base.engines.fileset.FileSetEngine.resolve_quantity`),
    then picks which sequence(s) to read: ``time_index`` (an axis
    position, ``method in {'index', 'all'}``) or ``time`` (a point in
    time, ``method in {'value', 'points'}`` -- :attr:`time_interp`
    ``'nearest'`` reads **exactly one** file (the closer of the two
    bracketing sequences, by weight -- the other is never opened, and
    :func:`~_pva.base.engines.fileset.blend` is never called);
    ``'linear'`` reads both bracketing sequences and blends them,
    :func:`~_pva.base.engines.fileset.blend`). A Table/Geometry
    directory set (a stack fileset) accepts ``method='all'`` only,
    same as its single-file form; a non-blank or wired ``time`` picks
    the nearest sequence (``linear`` is refused), and a blank ``time``
    falls back to ``time_index``.
    """

    __slots__ = ("_last_domains", "_upstream")

    def __init__(self, title: str | None = None) -> None:
        #: Cached axis domains, keyed by the ``remesh`` flag they were
        #: computed under -- lets a live ``remesh``/unit edit
        #: (:meth:`_on_param_change`) re-derive bounds immediately
        #: without waiting for the next stale-domains refresh.
        self._last_domains: dict[bool, tuple[AxisDomain, ...]] = {}
        #: The last successful domain refresh's upstream shape, or
        #: ``None`` (no reader connected / not yet refreshed) -- gates
        #: ``remesh``/``time_index``/``time``'s visibility (class
        #: docstring).
        self._upstream: _Upstream | None = None
        super().__init__(title)

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "reader",
                (Kind("generator", "reader"),),
                doc=(
                    "The reader (HDF, table, geometry file, or directory set) "
                    "that supplies the data"
                ),
            ),
            Port(
                "lps",
                (
                    Kind("primitive", "array"),
                    Kind("dataset", "stack"),
                    Kind("dataset", "grid"),
                ),
                optional=True,
                doc="Points to sample at (method = points)",
            ),
        )

    def declare_params(self) -> ParameterSet:
        entries = [
            Parameter(
                "method",
                ParamKind.CHOICE,
                "all",
                choices=["index", "value", "points", "all"],
                label="Method",
            ),
            Parameter(
                "remesh", ParamKind.BOOL, False, label="Remesh (resolve staggering)"
            ),
        ]
        for axis in ("r", "t", "p"):
            entries.append(
                Parameter(
                    f"{axis}_index",
                    ParamKind.INTRANGE,
                    None,
                    minimum=0,
                    label=f"{_AXIS_LABELS[axis]} window (index)",
                )
            )
        for axis in ("r", "t", "p"):
            entries.append(
                Parameter(
                    axis,
                    ParamKind.RANGE,
                    None,
                    unit_choices=list(_AXIS_UNITS[axis]),
                    label=f"{_AXIS_LABELS[axis]} window (value)",
                )
            )
        entries.append(Parameter("scales", ParamKind.BOOL, True, label="Return Scales"))
        entries.append(
            Parameter(
                "time_index",
                ParamKind.INT,
                None,
                minimum=0,
                step=1,
                label="Time Index",
            )
        )
        entries.append(Parameter("time", ParamKind.DATETIME, "", label="Time"))
        entries.append(
            Parameter(
                "time_interp",
                ParamKind.CHOICE,
                "nearest",
                choices=["nearest", "linear"],
                label="Time Interpolation",
            )
        )
        return ParameterSet(tuple(entries))

    def visible_params(self) -> tuple[str, ...]:
        if self._is_stack_fileset():
            # A stack (table/geometry) directory set carries no axis
            # windowing at all -- only the shared sequence axis
            # (module docstring, "Directory sets"); `method` stays
            # visible so a stale non-'all' value still surfaces its
            # own evaluate-time failure.
            return ("method", "time_index", "time", "time_interp")
        method = self.params["method"].value
        names = ["method"]
        if self._mas3():
            names.append("remesh")
        if method == "index":
            names += ["r_index", "t_index", "p_index"]
        elif method == "value":
            names += ["r", "t", "p"]
        if method != "points":
            names.append("scales")
        if self._has_sequences():
            if method in ("index", "all"):
                names.append("time_index")
            elif method in ("value", "points"):
                names += ["time", "time_interp"]
        return tuple(names)

    # -- output --------------------------------------------------------------

    def output_kind(self) -> Kind:
        if self.params["method"].value == "points":
            return Kind("dataset", "stack")
        scales = self.params["scales"].value
        if scales is None or scales:
            return Kind("dataset", "grid")
        return Kind("primitive", "array")

    def output_kinds(self) -> tuple[Kind, ...]:
        return (
            Kind("dataset", "grid"),
            Kind("primitive", "array"),
            Kind("dataset", "stack"),
        )

    # -- domains ---------------------------------------------------------

    def _mas3(self) -> bool:
        return (
            self._upstream is not None
            and self._upstream.kind in ("reader", "fileset")
            and self._upstream.mode == "mas"
            and self._upstream.rank == 3
        )

    def _has_sequences(self) -> bool:
        return self._upstream is not None and self._upstream.sequences is not None

    def _is_stack_fileset(self) -> bool:
        """True for a directory-set Table/Geometry reader (a stack
        fileset, class docstring): no axis domains at all, only a
        shared sequence axis."""
        return self._upstream is not None and self._upstream.mode == "stack"

    def on_input_kinds(self, port: str, kinds: tuple[Kind, ...] | None) -> None:
        if port == "reader" and kinds is None:
            self._upstream = None
            self._last_domains = {}

    @staticmethod
    def _engine_kind(
        engine: ReaderEngine | FileSetEngine | VectorFieldEngine,
    ) -> str:
        """``'vector_field'`` | ``'fileset'`` | ``'reader'`` (a
        :class:`TableEngine` or :class:`~_pva.base.engines.
        geometry_file.GeometryEngine` never reaches here --
        :meth:`refresh_domains`/:meth:`evaluate` special-case them
        before this is consulted)."""
        if isinstance(engine, VectorFieldEngine):
            return "vector_field"
        if isinstance(engine, FileSetEngine):
            return "fileset"
        return "reader"

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        """Re-derive the index/value window bounds from the reader's
        domains, at both ``remesh`` slots when the wired engine is a
        rank-3 mas reader, and (a directory set or a vector field) the
        ``time_index``/``time`` bounds/derived defaults from its shared
        sequence axis.  A table/geometry reader has nothing to window,
        directory set or not: a plain one resets ``_upstream`` outright,
        and a directory set's own per-file reader (probed via
        :meth:`~_pva.base.engines.fileset.FileSetEngine.probe`) only
        ever derives the shared time params (``mode='stack'``, no axis
        domains at all).  A vector field's own remesh is always forced True
        (:meth:`_mas3` excludes ``kind == 'vector_field'``, so both slots
        below are simply identical).  Failures leave the domains
        pending — never raise."""
        try:
            engine = self.require_engine(
                inputs,
                "reader",
                (
                    ReaderEngine,
                    TableEngine,
                    GeometryEngine,
                    FileSetEngine,
                    VectorFieldEngine,
                ),
            )
        except Exception:  # noqa: BLE001 -- domains stay pending
            return
        if isinstance(engine, (TableEngine, GeometryEngine)):
            self._upstream = None
            self._last_domains = {}
            return
        if isinstance(engine, FileSetEngine):
            try:
                probe = engine.probe(self.inputs["reader"].component)
            except Exception:  # noqa: BLE001 -- domains stay pending
                return
            if isinstance(probe, (TableEngine, GeometryEngine)):
                self._upstream = _Upstream("stack", None, engine.sequences, "fileset")
                self._last_domains = {}
                self._refresh_time_params(engine, engine.sequences)
                return
        kind = self._engine_kind(engine)
        try:
            if kind == "vector_field":
                domains_true = engine.axis_domains(remesh=True)
                domains_false = domains_true
                rank = len(domains_true)
            else:
                domains_false = engine.axis_domains(remesh=False)
                rank = len(domains_false)
                if engine.mode == "mas" and rank == 3:
                    domains_true = engine.axis_domains(remesh=True)
                else:
                    domains_true = domains_false
        except Exception:  # noqa: BLE001 -- domains stay pending
            return
        sequences = (
            engine.sequences
            if isinstance(engine, (FileSetEngine, VectorFieldEngine))
            else None
        )
        self._upstream = _Upstream(engine.mode, rank, sequences, kind)
        self._last_domains = {False: domains_false, True: domains_true}
        self._refresh_axis_params(self._active_remesh())
        if sequences is not None:
            self._refresh_time_params(engine, sequences)

    def _active_remesh(self) -> bool:
        return bool(self.params["remesh"].value) if self._mas3() else False

    def _refresh_axis_params(self, remesh: bool) -> None:
        """Re-derive ``{axis}_index`` and ``{axis}`` bounds/derived from
        the wired reader's domains.

        Index windows are bounded and exact: :attr:`~Parameter.minimum`/
        :attr:`~Parameter.maximum` track the domain's index range, and a
        window that now falls outside it is clamped to the axis (each
        endpoint pinned into ``[0, size - 1]``, widening ``hi`` up to
        ``lo`` first) rather than blanked, since the window still means
        something once clamped.  ``Parameter.set``'s own width-lock
        coercion applies on top of the clamp exactly as it would for any
        other edit, so a locked window keeps its width where the new
        bound leaves room, sliding down to end at the axis's last index
        otherwise -- unless the locked width itself no longer fits
        anywhere on the shrunk axis, which would slide the low endpoint
        negative and fail validation; that case blanks instead (full
        extent) rather than raising.  Value windows are advisory only:
        :attr:`~Parameter.derived` still shows the file's range (converted to the
        parameter's unit) so the editor's placeholder stays informative,
        but no ``minimum``/``maximum`` is set and an out-of-range value
        survives the refresh untouched -- the reader clips a value
        window to the grid at read time (:meth:`~_pva.base.engines.
        reader.ReaderEngine._call_mas`), so a window like ``(1.0, 1.0)``
        that rounds a hair below a 1.0-R_sun boundary is not silently
        blanked.
        """
        domains = self._last_domains.get(remesh)
        if domains is None:
            return
        by_name = {d.name: d for d in domains}
        for axis in ("r", "t", "p"):
            domain = by_name.get(axis)
            index_param = self.params[f"{axis}_index"]
            value_param = self.params[axis]
            if domain is None:
                index_param.enabled = False
                value_param.enabled = False
                continue
            index_param.enabled = True
            value_param.enabled = True
            # Quiet setters: a domain refresh is routine
            # bookkeeping, never a user edit.
            index_param.set_bounds(0, domain.size - 1)
            index_param.set_derived((0, domain.size - 1))
            value_param.set_bounds(None, None)
            if domain.lo is not None and domain.hi is not None:
                lo, hi = domain.lo, domain.hi
                if domain.unit is not None and value_param.unit is not None:
                    span = u.Quantity([lo, hi], domain.unit).to(value_param.unit)
                    lo, hi = float(span[0].value), float(span[1].value)
                value_param.set_derived((lo, hi))
            value = index_param.value
            if value is not None:
                lo, hi = value
                max_index = domain.size - 1
                if index_param.lock and (hi - lo) > max_index:
                    # The locked width itself no longer fits anywhere on
                    # the shrunk axis -- sliding it to end at max_index
                    # would push the low endpoint negative and
                    # Parameter.set's own width-lock coercion would
                    # raise. Blank (full extent) instead of failing a
                    # refresh that must never raise.
                    index_param.set(None, notify=False)
                else:
                    new_lo = min(max(lo, 0), max_index)
                    new_hi = min(max(hi, new_lo), max_index)
                    if (new_lo, new_hi) != (lo, hi):
                        index_param.set((new_lo, new_hi), notify=False)

    def _refresh_time_params(
        self, engine: FileSetEngine | VectorFieldEngine, sequences: tuple[int, ...]
    ) -> None:
        """Derive ``time_index``'s bounds/derived (an axis position,
        ``0 .. n - 1``) and ``time``'s bounds/derived (the first/last
        on-disk ISO timestamp) from the shared fileset/vector field time
        axis."""
        time_index_param = self.params["time_index"]
        time_index_param.set_bounds(0, len(sequences) - 1)
        time_index_param.set_derived(0)
        axis = engine.time_axis
        assert axis is not None  # `sequences is not None` implies a real axis
        first_iso = iso_from_mjd(axis.mjd[0])
        last_iso = iso_from_mjd(axis.mjd[-1])
        time_param = self.params["time"]
        time_param.set_bounds(first_iso, last_iso)
        time_param.set_derived(first_iso)

    def _on_param_change(self, param: Parameter) -> None:
        """Re-derive bounds immediately on a live ``remesh`` or window
        edit (most notably a unit change) -- the pane would otherwise
        show stale bounds/derived defaults until the next stale-domains
        refresh."""
        if param.name in ("remesh", "r", "t", "p") and self._last_domains:
            self._refresh_axis_params(self._active_remesh())
        super()._on_param_change(param)

    # -- evaluation --------------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> object:
        engine = self.require_engine(
            inputs,
            "reader",
            (
                ReaderEngine,
                TableEngine,
                GeometryEngine,
                FileSetEngine,
                VectorFieldEngine,
            ),
        )
        method = self.params["method"].value

        if isinstance(engine, (TableEngine, GeometryEngine)):
            if method != "all":
                self._fail("a table or geometry reader supports method='all' only")
            label = (
                "table readall"
                if isinstance(engine, TableEngine)
                else "geometry readall"
            )
            return self.run_engine(functools.partial(engine.call, "readall"), label)

        if isinstance(engine, FileSetEngine):
            return self._evaluate_fileset(engine, method, inputs)
        if isinstance(engine, VectorFieldEngine):
            return self._evaluate_vector_field(engine, method, inputs)
        return self._materialize(engine, method, inputs)

    def _resolve_index_step(
        self, time_axis: TimeAxis
    ) -> tuple[int, int | None, float, str | None]:
        """The ``time_index`` axis-position pick, shared by a grid
        fileset/vector field's ``index``/``all`` methods and a stack
        fileset's own blank-``time`` fallback (:meth:`_resolve_time_step`)."""
        sequences = time_axis.sequences
        index = self.params["time_index"].effective
        if index is None:
            index = 0
        if not (0 <= index < len(sequences)):
            self._fail(f"time_index {index} outside 0..{len(sequences) - 1}")
        return sequences[index], None, 0.0, None

    def _resolve_time_step(
        self, time_axis: TimeAxis, method: str, *, stack: bool = False
    ) -> tuple[int, int | None, float, str | None]:
        """Read's own sequence-selection over a shared
        :class:`~_pva.base.timeaxis.TimeAxis` (a directory set's or a
        vector field's alike): ``(seq_lo, seq_hi, w, interp)`` -- ``seq_hi
        is None`` means "read exactly ``seq_lo``" (an index/all pick,
        or a nearest/exact time hit -- nearest reads exactly one file,
        no second read, no blend call at all); otherwise the caller
        blends ``seq_lo``/
        ``seq_hi`` by ``w`` under ``interp``.

        ``stack=True`` (a stack fileset -- a directory-set Table/
        Geometry reader) ignores ``method`` for this dispatch: a
        non-blank ``time`` (its raw :attr:`~_pva.base.params.Parameter.
        value`/:attr:`~_pva.base.params.Parameter.is_blank` -- unlike
        the grid branch below, this never falls through to ``time``'s
        own presentation-only derived default) always resolves the
        nearest sequence alone (a set ``time_interp`` of ``'linear'``
        fails outright -- a table/geometry payload carries no natural
        interpolation surface to blend); a blank ``time`` falls back to
        ``time_index``, same as a grid fileset's own ``index``/``all``
        branch below -- a DateTime node wired to ``time`` drives the
        step either way."""
        if stack:
            time_param = self.params["time"]
            if time_param.is_blank:
                return self._resolve_index_step(time_axis)
            if self.params["time_interp"].value == "linear":
                self._fail(
                    "linear interpolation is not available for table or "
                    "geometry file sets; use nearest"
                )
            seq_lo, seq_hi, w = time_axis.neighbors(mjd_from_iso(time_param.value))
            seq = seq_lo if w <= 0.5 else seq_hi
            return seq, None, 0.0, None
        if method in ("index", "all"):
            return self._resolve_index_step(time_axis)
        # 'value' / 'points': resolve the bracketing sequence(s) from `time`.
        iso = self.params["time"].effective
        if iso is None:
            self._fail("time is blank and no derived default is available")
        seq_lo, seq_hi, w = time_axis.neighbors(mjd_from_iso(iso))
        interp = self.params["time_interp"].value
        if interp == "nearest" or seq_hi == seq_lo:
            seq = seq_lo if w <= 0.5 else seq_hi
            return seq, None, 0.0, None
        return seq_lo, seq_hi, w, interp

    def _evaluate_fileset(
        self, engine: FileSetEngine, method: str, inputs: dict[str, object]
    ) -> object:
        quantity = engine.resolve_quantity(self.inputs["reader"].component)
        view = engine.sub(quantity)
        probe = view.reader(view.sequences[0])
        if isinstance(probe, (TableEngine, GeometryEngine)):
            if method != "all":
                self._fail("a table or geometry reader supports method='all' only")
            seq, _, _, _ = self._resolve_time_step(view.time_axis, method, stack=True)
            reader = view.reader(seq)
            label = (
                "table readall"
                if isinstance(reader, TableEngine)
                else "geometry readall"
            )
            return self.run_engine(functools.partial(reader.call, "readall"), label)
        seq_lo, seq_hi, w, interp = self._resolve_time_step(view.time_axis, method)
        result_lo = self._materialize(view.reader(seq_lo), method, inputs)
        if seq_hi is None:
            return result_lo
        result_hi = self._materialize(view.reader(seq_hi), method, inputs)
        return blend(result_lo, result_hi, w, mode=interp)

    def _evaluate_vector_field(
        self, engine: VectorFieldEngine, method: str, inputs: dict[str, object]
    ) -> object:
        """A vector field dot's own component (a scalar dot drag) picks
        one merged name via ``members=(component,)``; unaddressed
        (``component is None``) forwards every merged name."""
        component = self.inputs["reader"].component
        members = (component,) if component is not None else None
        if method == "points":
            return self._materialize_vector_field_points(engine, inputs, members)
        time_axis = engine.time_axis
        if time_axis is None:
            return self._materialize_vector_field(engine, method, members, sequence=None)
        seq_lo, seq_hi, w, interp = self._resolve_time_step(time_axis, method)
        result_lo = self._materialize_vector_field(engine, method, members, sequence=seq_lo)
        if seq_hi is None:
            return result_lo
        result_hi = self._materialize_vector_field(engine, method, members, sequence=seq_hi)
        return blend(result_lo, result_hi, w, mode=interp)

    def _window_kwargs(self, method: str) -> tuple[str, dict[str, Any]]:
        """The forwarded window kwargs for one materialization routine
        -- shared by a plain :class:`ReaderEngine`, a directory set's
        per-sequence reader, and a vector field alike.  ``time_index``/
        ``time``/``time_interp`` are Read's own sequence-selection
        params (:meth:`_evaluate_fileset`/:meth:`_evaluate_vector_field`),
        never forwarded to the engine call itself."""
        forwarded = self.params.forwarded()
        for name in ("method", "time_index", "time", "time_interp"):
            forwarded.pop(name, None)
        if method == "index":
            routine = "slice"
            for axis in ("r", "t", "p"):
                forwarded.pop(axis, None)
                index_value = forwarded.pop(f"{axis}_index", None)
                if index_value is not None:
                    forwarded[axis] = index_value
        elif method == "value":
            routine = "vslice"
            for axis in ("r", "t", "p"):
                forwarded.pop(f"{axis}_index", None)
        else:  # 'all'
            routine = "readall"
            for axis in ("r", "t", "p"):
                forwarded.pop(axis, None)
                forwarded.pop(f"{axis}_index", None)
        if not self._mas3():
            forwarded.pop("remesh", None)
        return routine, forwarded

    @staticmethod
    def _degrade_raw_windows(
        forwarded: dict[str, Any], mode: str, routine: str
    ) -> None:
        """A raw reader/vector field has no unit metadata on a ``vslice``
        window: forward bare (unitless) values instead of a Quantity
        (shared by :meth:`_materialize` and :meth:`_materialize_vector_field`,
        keyed on ``engine.mode`` either way)."""
        if routine == "vslice" and mode == "raw":
            for axis in ("r", "t", "p"):
                window = forwarded.get(axis)
                if isinstance(window, u.Quantity):
                    forwarded[axis] = tuple(float(v) for v in window.value)

    def _materialize(
        self, engine: ReaderEngine, method: str, inputs: dict[str, object]
    ) -> object:
        """Run one materialization against a single, already-resolved
        :class:`ReaderEngine` -- the plain single-file path, and each
        of a directory set's per-sequence reads alike."""
        if method == "points":
            points_payload = inputs.get("lps")
            if points_payload is None:
                self._fail("requires launch points on the 'lps' port")
            try:
                points = launch_points_from(points_payload)
            except EvaluationError as exc:
                self._fail(str(exc), cause=exc)
            sampled = self.run_engine(
                functools.partial(engine.call, "interpolate"),
                "interpolate",
                points=points,
            )
            values = sampled.quantity if isinstance(sampled, Array) else sampled
            return StackDataset(
                u.Quantity(points[0], u.R_sun),
                u.Quantity(points[1], u.rad),
                u.Quantity(points[2], u.rad),
                {"sampled": values},
            )

        routine, forwarded = self._window_kwargs(method)
        self._degrade_raw_windows(forwarded, engine.mode, routine)

        return self.run_engine(
            functools.partial(engine.call, routine),
            f"reader routine {routine!r}",
            **forwarded,
        )

    def _materialize_vector_field(
        self,
        engine: VectorFieldEngine,
        method: str,
        members: tuple[str, ...] | None,
        *,
        sequence: int | None,
    ) -> object:
        """Run one windowed (readall/slice/vslice) materialization
        against a vector field handle, merged across every (or the
        addressed) member(s)."""
        routine, forwarded = self._window_kwargs(method)
        # A vector field's remesh is always forced True -- never popped,
        # regardless of _window_kwargs's own mas3-gated pop (the row is
        # hidden; there is no user value to respect here).
        forwarded["remesh"] = True
        self._degrade_raw_windows(forwarded, engine.mode, routine)
        if members is not None:
            forwarded["members"] = members
        return self.run_engine(
            functools.partial(engine.call, routine),
            f"vector field routine {routine!r}",
            sequence=sequence,
            **forwarded,
        )

    def _materialize_vector_field_points(
        self,
        engine: VectorFieldEngine,
        inputs: dict[str, object],
        members: tuple[str, ...] | None,
    ) -> StackDataset:
        points_payload = inputs.get("lps")
        if points_payload is None:
            self._fail("requires launch points on the 'lps' port")
        try:
            points = launch_points_from(points_payload)
        except EvaluationError as exc:
            self._fail(str(exc), cause=exc)
        time_axis = engine.time_axis
        if time_axis is None:
            return self._interpolate_vector_field(engine, points, members, None)
        seq_lo, seq_hi, w, interp = self._resolve_time_step(time_axis, "points")
        result_lo = self._interpolate_vector_field(engine, points, members, seq_lo)
        if seq_hi is None:
            return result_lo
        result_hi = self._interpolate_vector_field(engine, points, members, seq_hi)
        return blend(result_lo, result_hi, w, mode=interp)

    def _interpolate_vector_field(
        self,
        engine: VectorFieldEngine,
        points: np.ndarray,
        members: tuple[str, ...] | None,
        sequence: int | None,
    ) -> StackDataset:
        """One vector field ``interpolate`` call, split by name into a
        stack of N named value arrays -- a single addressed name
        (``members`` a 1-tuple) uses the plain single-reader ``Read``
        convention (``'sampled'``) instead of that one name, so a
        scalar dot drag behaves exactly like a plain reader's own
        points read."""
        kwargs: dict[str, Any] = {"points": points}
        if members is not None:
            kwargs["members"] = members
        sampled = self.run_engine(
            functools.partial(engine.call, "interpolate"),
            "vector field interpolate",
            sequence=sequence,
            **kwargs,
        )
        values = sampled.quantity if isinstance(sampled, Array) else sampled
        names = members if members is not None else engine.value_names
        stack_values = (
            {"sampled": values[0]} if len(names) == 1 else dict(zip(names, values))
        )
        return StackDataset(
            u.Quantity(points[0], u.R_sun),
            u.Quantity(points[1], u.rad),
            u.Quantity(points[2], u.rad),
            stack_values,
        )


# ---------------------------------------------------------------------------
# Tracer materializers
# ---------------------------------------------------------------------------


def _trace_params() -> list[Parameter]:
    """The shared launch-point / buffer / line-values parameters,
    seeded from the settings creation defaults.

    ``values`` selects the single value array attached to the emitted
    ``FieldLines`` (SCHEMA: Plot colors by the first value array, so
    the payload must never carry more than one); ``r0``/``r1``/``atol``
    configure the ``polarity`` boundary check and are irrelevant
    otherwise (:meth:`_TraceLaunchMixin.visible_params`).  ``r0``/``r1``
    start blank -- :meth:`_TraceLaunchMixin._derive_boundaries` derives
    a presentation default from the wired Tracer(s)' own mapfl domain.
    """
    settings = get_settings()
    return [
        Parameter(
            "n",
            ParamKind.INT,
            int(settings.get("tracer.n")),
            minimum=1,
            maximum=100_000,
            label="Launch Points (n)",
        ),
        Parameter(
            "r",
            ParamKind.FLOAT,
            float(settings.get("tracer.r")),
            minimum=1.0,
            unit="R_sun",
            label="Launch Radius",
        ),
        Parameter(
            "buffer_size",
            ParamKind.INT,
            int(settings.get("tracer.buffer_size")),
            minimum=10,
            label="Max Steps / Line",
        ),
        Parameter(
            "values",
            ParamKind.CHOICE,
            "none",
            choices=["none", "polarity", "length"],
            label="Line Values",
        ),
        Parameter(
            "r0",
            ParamKind.FLOAT,
            None,
            minimum=0.0,
            unit="R_sun",
            label="Inner Boundary",
        ),
        Parameter(
            "r1",
            ParamKind.FLOAT,
            None,
            minimum=0.0,
            unit="R_sun",
            label="Outer Boundary",
        ),
        Parameter(
            "atol",
            ParamKind.FLOAT,
            _POLARITY_ATOL,
            minimum=0.0,
            unit="R_sun",
            label="Boundary Tolerance (atol)",
        ),
    ]


def _lps_port() -> Port:
    """The optional launch-points port, shared by every trace node;
    while connected it shadows the ``n`` / ``r`` lattice parameters."""
    return Port(
        "lps",
        (
            Kind("primitive", "array"),
            Kind("dataset", "stack"),
            Kind("dataset", "grid"),
        ),
        optional=True,
        shadows=("n", "r"),
        label="Launch points",
        doc=(
            "Launch points for the traced lines; replaces the n/r "
            "lattice while connected"
        ),
    )


def _broadcast(values: np.ndarray, n_points: int) -> np.ndarray:
    """Per-line ``(M,)`` values broadcast to the FieldLines per-point
    ``(M, N)`` convention."""
    return np.repeat(np.asarray(values)[:, None], n_points, axis=1)


class _TraceLaunchMixin:
    """Shared launch-point kwargs assembly and line-values selection for
    the trace materializers (``_TraceNodeBase`` and
    ``TraceMultiDomainNode``).

    A connected ``lps`` port already shadows (disables) the ``n`` / ``r``
    lattice parameters (``Port.shadows``, honored generically by the
    Graph), so ``ParameterSet.forwarded()`` excludes them on its own --
    no manual ``kwargs.pop`` needed for those (a pop would
    silently mask a shadowing regression instead of surfacing it).
    ``values``/``r0``/``r1``/``atol`` are never shadowed -- they select
    and configure the emitted ``FieldLines.values`` array, not the
    trace call itself -- so :meth:`_launch_kwargs` excludes them from
    the engine call explicitly.
    """

    __slots__ = ()

    #: Declared params that configure the `values` choice -- excluded
    #: from what reaches `TracerEngine.call` / `trace_multi_domain`,
    #: neither of which knows these keywords.
    _VALUE_PARAM_NAMES: ClassVar[tuple[str, ...]] = ("values", "r0", "r1", "atol")

    def _launch_kwargs(self, inputs: dict[str, object]) -> dict[str, Any]:
        """``self.params.forwarded()`` -- minus the line-values params
        -- plus ``launch_points`` when ``lps`` is connected."""
        kwargs: dict[str, Any] = self.params.forwarded()
        for name in self._VALUE_PARAM_NAMES:
            kwargs.pop(name, None)
        lps = inputs.get("lps")
        if lps is not None:
            try:
                kwargs["launch_points"] = launch_points_from(lps)
            except EvaluationError as exc:
                self._fail(str(exc), cause=exc)
        return kwargs

    def visible_params(self) -> tuple[str, ...]:
        """Every declared param; ``r0``/``r1``/``atol`` show only while
        ``values == "polarity"`` (the only line-values choice they
        configure)."""
        names = [param.name for param in self.params.declared]
        if self.params["values"].value != "polarity":
            names = [name for name in names if name not in ("r0", "r1", "atol")]
        return tuple(names)

    def _derive_boundaries(self, r0: float, r1: float) -> None:
        """Quietly set the ``r0``/``r1`` derived defaults (SCHEMA,
        derived defaults) -- never fires the change hook:
        ``refresh_domains`` -- the only caller -- runs inside the dirty
        walk / selection-time interface refresh."""
        self.params["r0"].set_derived(float(r0))
        self.params["r1"].set_derived(float(r1))

    def _line_values(self, result: TraceBundle, br_path: str) -> dict[str, np.ndarray]:
        """The single value array attached to the emitted ``FieldLines``,
        per the ``values`` choice: ``none`` -> ``{}``; ``length`` -> the
        per-line length (mapfl's own ``integral`` when the engine result
        carries one, else :func:`~_pva.base.engines.tracer.
        bundle_lengths`); ``polarity`` -> :func:`~_pva.base.engines.
        tracer.fieldline_polarity` against the resolved boundary radii.
        Never more than one array (SCHEMA: Plot colors by the *first*
        value array, so a payload carrying ``integral``/``to_boundary``/
        ``recross`` alongside a chosen array would silently mismatch).

        Raises
        ------
        EvaluationError
            If ``polarity`` is requested and ``r0``/``r1`` cannot be
            resolved (no explicit value and no derived default yet).
        """
        choice = self.params["values"].value
        if choice in (None, "none"):
            return {}
        n_points = result.n_points
        if choice == "length":
            integral = result.values.get("integral")
            lengths = (
                integral[:, 0]
                if integral is not None
                else bundle_lengths(result.bundle)
            )
            return {"length": _broadcast(lengths, n_points)}
        # choice == "polarity"
        r0 = self.params["r0"].effective
        r1 = self.params["r1"].effective
        if r0 is None or r1 is None:
            self._fail(
                "'polarity' line values require the inner/outer boundary "
                "radii to be resolved (refresh the graph, or set r0/r1 "
                "explicitly)"
            )
        atol = self.params["atol"].effective
        atol = _POLARITY_ATOL if atol is None else float(atol)
        polarity = fieldline_polarity(
            br_path, result.bundle, float(r0), float(r1), atol=atol
        )
        return {"polarity": _broadcast(polarity, n_points)}


class _TraceNodeBase(_TraceLaunchMixin, MaterializerNode):
    """Shared single-domain trace implementation."""

    __slots__ = ()

    #: The engine routine this node runs.
    _ROUTINE: ClassVar[str] = "trace_fwd"

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "tracer",
                (Kind("generator", "tracer"),),
                doc="The Tracer that supplies the magnetic field",
            ),
            _lps_port(),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(tuple(_trace_params()))

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        """Derive ``r0``/``r1`` from the wired Tracer's own base mapfl
        domain radii (:meth:`~_pva.base.engines.tracer.TracerEngine.
        domain_radii`).  Failures leave the domains pending -- never
        raise (like the Reader materializers)."""
        try:
            engine = self.require_engine(inputs, "tracer", TracerEngine)
            r0, r1 = engine.domain_radii()
        except Exception:  # noqa: BLE001 -- domains stay pending
            return
        self._derive_boundaries(r0, r1)

    def evaluate(self, inputs: dict[str, object]) -> FieldLines:
        engine = self.require_engine(inputs, "tracer", TracerEngine)
        kwargs = self._launch_kwargs(inputs)
        result = self.run_engine(
            functools.partial(engine.call, self._ROUTINE),
            f"trace routine {self._ROUTINE!r}",
            **kwargs,
        )
        return FieldLines.from_bundle(
            result.bundle, self._line_values(result, engine.paths[0])
        )


@register_node(
    family="materializers",
    icon="mdi.arrow-up-bold",
    menu_path=("Generators", "Tracer"),
    name="Trace Forward",
)
class TraceForwardNode(_TraceNodeBase):
    """``[tracer, lps?] -> dataset(stack)`` — trace along the field."""

    __slots__ = ()

    _ROUTINE: ClassVar[str] = "trace_fwd"


@register_node(
    family="materializers",
    icon="mdi.arrow-down-bold",
    menu_path=("Generators", "Tracer"),
    name="Trace Backward",
)
class TraceBackwardNode(_TraceNodeBase):
    """``[tracer, lps?] -> dataset(stack)`` — trace against the field."""

    __slots__ = ()

    _ROUTINE: ClassVar[str] = "trace_bwd"


@register_node(
    family="materializers",
    icon="mdi.arrow-up-down-bold",
    menu_path=("Generators", "Tracer"),
    name="Trace Forward & Backward",
)
class TraceBothNode(_TraceNodeBase):
    """``[tracer, lps?] -> dataset(stack)`` — both directions, joined
    per launch point."""

    __slots__ = ()

    _ROUTINE: ClassVar[str] = "trace_fbwd"


@register_node(
    family="materializers",
    icon="mdi.swap-vertical-bold",
    menu_path=("Generators", "Tracer"),
    name="Trace Multi Domain",
)
class TraceMultiDomainNode(_TraceLaunchMixin, MaterializerNode):
    """``[cor, hel: generator(tracer), lps?] -> dataset(stack)`` —
    inter-domain tracing over two wired Tracer generators.

    Wraps :func:`~_pva.base.engines.tracer.trace_multi_domain`
    (mapflpy's ``_inter_domain_tracing``): forward + backward from
    launch points in either domain, joined at ``r_interface``.  The
    two domains' field files and mapfl params live on their own Tracer
    generators; this node holds only the coordination params and
    borrows the subprocesses of its inputs.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "cor",
                (Kind("generator", "tracer"),),
                doc="Tracer for the coronal domain",
            ),
            Port(
                "hel",
                (Kind("generator", "tracer"),),
                doc="Tracer for the heliospheric domain",
            ),
            _lps_port(),
        )

    def declare_params(self) -> ParameterSet:
        entries = _trace_params()
        entries.extend(
            (
                Parameter(
                    "maxiter",
                    ParamKind.INT,
                    10,
                    minimum=1,
                    label="Max Recross Iterations",
                ),
                Parameter(
                    "r_interface",
                    ParamKind.FLOAT,
                    30.0,
                    minimum=1.0,
                    unit="R_sun",
                    label="Interface Radius",
                ),
                Parameter(
                    "helio_shift",
                    ParamKind.FLOAT,
                    0.0,
                    unit_choices=("deg", "rad"),
                    label="Heliospheric Phi Shift",
                ),
                Parameter(
                    "rtol",
                    ParamKind.FLOAT,
                    1e-5,
                    minimum=0.0,
                    label="Interface Tolerance (rtol)",
                ),
            )
        )
        return ParameterSet(tuple(entries))

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        """Derive ``r0`` from the coronal Tracer's inner domain radius
        and ``r1`` from the heliospheric Tracer's outer domain radius.
        Failures leave the domains pending -- never raise."""
        try:
            cor = self.require_engine(inputs, "cor", TracerEngine)
            hel = self.require_engine(inputs, "hel", TracerEngine)
            r0 = cor.domain_radii()[0]
            r1 = hel.domain_radii()[1]
        except Exception:  # noqa: BLE001 -- domains stay pending
            return
        self._derive_boundaries(r0, r1)

    def evaluate(self, inputs: dict[str, object]) -> FieldLines:
        cor = self.require_engine(inputs, "cor", TracerEngine)
        hel = self.require_engine(inputs, "hel", TracerEngine)
        kwargs = self._launch_kwargs(inputs)
        result = self.run_engine(
            functools.partial(trace_multi_domain, cor, hel),
            "multi-domain trace",
            **kwargs,
        )
        return FieldLines.from_bundle(
            result.bundle, self._line_values(result, cor.paths[0])
        )


# ---------------------------------------------------------------------------
# Spacecraft materializer
# ---------------------------------------------------------------------------


@register_node(
    family="materializers",
    icon="mdi.satellite-variant",
    menu_path=("Generators", "Spacecraft"),
    name="Spacecraft Read",
)
class SpacecraftReadNode(MaterializerNode):
    """``[sc: generator(spacecraft)] -> dataset(stack)`` — reads the
    Spacecraft generator's already-sampled trajectory (module docstring,
    replacing the former Fetch Ephemeris / Fetch In Situ Data
    pair).  One drag per addressable dot: the ``sc`` port's own
    ``Port.component`` selects ``'ephemeris'`` (points + time only), one
    quantity name (points + that quantity + time), or -- unconnected,
    ``component is None`` -- everything the generator carries (SCHEMA:
    deliberately differs from a FileSet's Rule 3, where
    None + several quantities is an error; a stack can legitimately
    carry many value arrays at once, so there is no ambiguity to guard
    against here).

    ``time_mode`` narrows *within* the generator's own sampled rows —
    the generator's time definition selects which hourly rows exist at
    all (row selection, never resampling); this node's own
    ``time``/``t_start``/``t_end`` only pick among that already-selected
    set: ``'all'`` (default) keeps every sampled row (index stepping
    stays on the existing ``Slice`` node); ``'instant'`` keeps the one
    row nearest ``time`` (more than an hour away raises); ``'window'``
    keeps every row within ``[t_start, t_end]`` inclusive (a blank end
    opens to the sampled axis's own bound; an empty result raises).

    Declares no ``target``/``component`` params of its own — the ``sc``
    port's ``Port.component`` is the only addressing mechanism.
    """

    __slots__ = ("last_warnings",)

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        #: Row-selection warnings (dropped/collapsed times) and clamp
        #: warnings from the most recent :meth:`evaluate` (mirrors
        #: ``SpacecraftEngine.last_warnings``); empty until the first
        #: read.  Routed to the terminal (duck-typed, ``worker.py``).
        self.last_warnings: tuple[str, ...] = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "sc",
                (Kind("generator", "spacecraft"),),
                doc=(
                    "The Spacecraft handle; drag its ephemeris dot or "
                    "one quantity dot to select what to read"
                ),
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "time_mode",
                    ParamKind.CHOICE,
                    "all",
                    choices=["all", "instant", "window"],
                    label="Time Mode",
                ),
                Parameter("time", ParamKind.DATETIME, None, label="Time"),
                Parameter("t_start", ParamKind.DATETIME, None, label="Start"),
                Parameter("t_end", ParamKind.DATETIME, None, label="End"),
                Parameter("cache", ParamKind.BOOL, True, label="Use Fetch Cache"),
            )
        )

    def visible_params(self) -> tuple[str, ...]:
        mode = self.params["time_mode"].value
        names = ["time_mode"]
        if mode == "instant":
            names.append("time")
        elif mode == "window":
            names += ["t_start", "t_end"]
        names.append("cache")
        return tuple(names)

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    # -- domains ---------------------------------------------------------

    def on_input_kinds(self, port: str, kinds: tuple[Kind, ...] | None) -> None:
        if port == "sc" and kinds is None:
            for name in ("time", "t_start", "t_end"):
                self.params[name].set_derived(None)

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        """Derive ``time``/``t_start``/``t_end``'s derived defaults from
        the wired Spacecraft's own :meth:`~_pva.base.engines.spacecraft.
        SpacecraftEngine.window` (no I/O).  Failures (or a body with no
        known window, e.g. a planet) leave the derived defaults unset —
        never raise."""
        try:
            engine = self.require_engine(inputs, "sc", SpacecraftEngine)
            lo, hi = engine.window()
        except Exception:  # noqa: BLE001 -- domains stay pending
            return
        if lo is None or hi is None:
            for name in ("time", "t_start", "t_end"):
                self.params[name].set_derived(None)
            return
        self.params["time"].set_derived(lo)
        self.params["t_start"].set_derived(lo)
        self.params["t_end"].set_derived(hi)

    # -- evaluation --------------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> StackDataset:
        # Reset up front: a failed read must not leave a stale warning
        # behind from a previous, successful one.
        self.last_warnings = ()
        engine = self.require_engine(inputs, "sc", SpacecraftEngine)
        kwargs = self.params.forwarded()
        time_mode = kwargs.pop("time_mode", "all")
        if time_mode != "instant":
            kwargs.pop("time", None)
        if time_mode != "window":
            kwargs.pop("t_start", None)
            kwargs.pop("t_end", None)
        component = self.inputs["sc"].component
        result = self.run_engine(
            functools.partial(engine.call, "read"),
            "spacecraft read",
            component=component,
            time_mode=time_mode,
            **kwargs,
        )
        self.last_warnings = tuple(engine.last_warnings)
        return result
