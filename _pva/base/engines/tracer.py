"""The Tracer engine: a persistent mapflpy ``TracerMP`` subprocess.

Wraps one :class:`mapflpy.tracer.TracerMP` — a subprocess hosting the
Fortran ``mapfl`` tracing engine — per SCHEMA (Generators > Tracer):

- **File paths are forwarded, not data.**  The engine is constructed
  from the three magnetic-field component paths (``br`` / ``bt`` /
  ``bp``); the subprocess reads the fields itself.
- **The mapfl parameter dictionary is sparse.**  The tracer object is
  dict-like over :data:`mapflpy.tracer.DEFAULT_PARAMS` (84 plain-scalar
  entries).  A base override mapping may be supplied at construction;
  each :meth:`TracerEngine.call` additionally applies that call's
  overrides and — for determinism (Rule 7) — resets any override a
  previous call applied that the current call does not, so the
  effective parameters are always ``DEFAULT_PARAMS ∪ base ∪ call``.
- **Launch points** are either supplied explicitly as a ``(3, N)``
  array (r in R_sun, t/p in radians, Carrington frame) or generated
  from the ``n`` / ``r`` parameters via
  :func:`mapflpy.utils.fetch_default_launch_points` (a deterministic
  Fibonacci lattice of ``n`` points at radius ``r``).
- **Hard interrupt** (SCHEMA, Execution model): :meth:`interrupt` is
  kill-only and safe from any thread — it kills the subprocess and
  sets a flag, without disconnecting (a message send plus
  ``join(timeout=5)``, which would block the calling thread).  The
  actual disposal happens on the worker thread, at the next
  :meth:`TracerEngine.build` (via :meth:`call` or an explicit
  rebuild), which then starts a fresh subprocess.
- **Subprocess timeout** is the ``tracer.timeout`` live setting
  (:func:`tracer_timeout`): applied when the subprocess is built and
  refreshed on the live handle before every call, so a change takes
  effect on the next trace with no subprocess restart.
- **Interpreter exit**: every built
  engine is tracked in a module registry, and an ``atexit`` hook
  disconnects any subprocess still connected at exit.  Without it, a
  headless script that traces and exits without :meth:`TracerEngine.
  dispose` hangs forever: ``multiprocessing``'s own atexit handler
  joins every live child with no timeout while the ``TracerMP`` worker
  sits in a blocking read waiting for a command that never comes.
  ``atexit`` runs callbacks last-registered-first, so this module
  imports ``multiprocessing.util`` (which registers that join) *before*
  registering its own hook, guaranteeing the disconnect runs first.

:meth:`TracerEngine.call` returns a :class:`TraceBundle`: the
``(M, 3, N)`` coordinate bundle (M lines × (r, t, p) × N points, the
FieldLines convention) plus the per-line ``integral`` value array
broadcast per point.  Unreached buffer tail points are NaN — the
in-band gap marker (SCHEMA, Numeric conventions).
"""

from __future__ import annotations

import atexit
import contextlib
import multiprocessing.util  # noqa: F401 -- registers multiprocessing's atexit join first
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import astropy.units as u
import numpy as np
from mapflpy.scripts import _inter_domain_tracing
from mapflpy.tracer import DEFAULT_BUFFER_SIZE, DEFAULT_PARAMS, TracerMP
from mapflpy.utils import fetch_default_launch_points

from ..errors import EngineError
from ..geometry import rtp_to_xyz
from ..primitives import FileRef
from ..registries import register_engine
from ..settings import get_settings
from .abc import Engine

__all__ = [
    "MAPFL_DEFAULTS",
    "ROUTINES",
    "TraceBundle",
    "TracerEngine",
    "bundle_lengths",
    "fieldline_polarity",
    "trace_multi_domain",
    "tracer_timeout",
]

#: The mapfl engine's own defaults (the passthrough seed; read-only).
MAPFL_DEFAULTS: Mapping[str, Any] = DEFAULT_PARAMS

#: The materialization routines this engine serves — one per
#: direction of the Trace Domain materializer (forward / backward /
#: forward & backward).
ROUTINES: tuple[str, str, str] = ("trace_fwd", "trace_bwd", "trace_fbwd")


@dataclass(frozen=True, slots=True)
class TraceBundle:
    """One trace result: coordinates plus per-point value arrays.

    Parameters
    ----------
    bundle : numpy.ndarray
        The ``(M, 3, N)`` coordinate bundle — M field lines, axis 1
        holding (r, t, p), N points per line.  PSI convention: r in
        R_sun, t/p in radians; unreached buffer points are NaN.
    values : dict of str to numpy.ndarray
        Named per-point value arrays of shape ``(M, N)`` (``'integral'``
        — the field-aligned integral, broadcast per point).
    """

    bundle: np.ndarray
    values: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_lines(self) -> int:
        """M — the number of field lines."""
        return int(self.bundle.shape[0])

    @property
    def n_points(self) -> int:
        """N — the number of points per line."""
        return int(self.bundle.shape[2])


def _to_float(value: Any, unit: u.UnitBase, what: str) -> float:
    """Coerce a bare number or Quantity to a float in *unit*.

    Shared by :class:`TracerEngine` and :func:`trace_multi_domain` for
    every mapfl-bound Quantity→float coercion (previously
    duplicated, and in ``trace_multi_domain`` unwrapped to a bare
    :class:`~astropy.units.UnitConversionError` ahead of that
    function's own ``try``).

    Raises
    ------
    EngineError
        If *value* is a Quantity that does not convert to *unit*.
    """
    if isinstance(value, u.Quantity):
        try:
            value = value.to(unit).value
        except u.UnitConversionError as exc:
            raise EngineError(
                f"{what} must be a {unit.physical_type}; got unit {value.unit}"
            ) from exc
    return float(value)


def tracer_timeout() -> float:
    """The live ``tracer.timeout`` setting, in seconds.

    The single seam :meth:`TracerEngine.build` and
    :meth:`TracerEngine._refresh_timeout` read -- tests set it via
    ``get_settings().set("tracer.timeout", ...)`` or monkeypatch this
    function directly.
    """
    return float(get_settings().get("tracer.timeout"))


#: Every :class:`TracerEngine` whose subprocess is currently connected,
#: keyed by ``id`` (engines carry no ``__weakref__`` slot): added by
#: :meth:`TracerEngine.build`, removed by :meth:`TracerEngine.dispose`.
#: Read only by :func:`_disconnect_live_tracers` (module docstring,
#: "Interpreter exit").
_LIVE_ENGINES: dict[int, TracerEngine] = {}


def _disconnect_live_tracers() -> None:
    """``atexit`` hook: dispose every still-connected tracer engine so
    ``multiprocessing``'s own exit handler has no live worker left to
    join (module docstring, "Interpreter exit").  Best-effort: one
    engine failing to disconnect never blocks the others."""
    for engine in list(_LIVE_ENGINES.values()):
        with contextlib.suppress(Exception):
            engine.dispose()


atexit.register(_disconnect_live_tracers)


@register_engine("tracer")
class TracerEngine(Engine):
    """A persistent mapfl tracing subprocess over three field files.

    Parameters
    ----------
    br, bt, bp : FileRef or path-like
        The magnetic-field component files, forwarded by path.
    mapfl_params : mapping, optional
        Base sparse overrides over :data:`MAPFL_DEFAULTS`, applied at
        every call beneath the call's own overrides.

    Raises
    ------
    EngineError
        If ``mapfl_params`` contains a key mapfl does not define.
    """

    __slots__ = (
        "_br",
        "_bt",
        "_bp",
        "_base",
        "_mesh_radii",
        "_tracer",
        "_applied",
        "_kill_pending",
    )

    subtype: ClassVar[str] = "tracer"
    supports_interrupt: ClassVar[bool] = True

    def __init__(
        self,
        br: FileRef | os.PathLike[str] | str,
        bt: FileRef | os.PathLike[str] | str,
        bp: FileRef | os.PathLike[str] | str,
        mapfl_params: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self._br = os.fspath(br)
        self._bt = os.fspath(bt)
        self._bp = os.fspath(bp)
        self._base = dict(mapfl_params) if mapfl_params else {}
        self._check_mapfl_keys(self._base)
        #: The field's main-mesh radial extent in PSI_rsun (the file's
        #: own coordinate, mapfl's too), pushed by the Tracer node; None
        #: while unknown.
        self._mesh_radii: tuple[float, float] | None = None
        self._tracer: Any = None
        self._applied: dict[str, Any] = {}
        #: Set by :meth:`interrupt` (any thread); cleared — and the
        #: killed subprocess actually disposed — by the next
        #: :meth:`build` on the worker thread.
        self._kill_pending = False

    # -- identity ----------------------------------------------------------

    @property
    def paths(self) -> tuple[str, str, str]:
        """The (br, bt, bp) field-file paths."""
        return (self._br, self._bt, self._bp)

    def set_paths(
        self,
        br: FileRef | os.PathLike[str] | str,
        bt: FileRef | os.PathLike[str] | str,
        bp: FileRef | os.PathLike[str] | str,
    ) -> None:
        """Swap the field-file paths **without a subprocess restart**
        (SCHEMA, Tracer ``time``): a same-source time-step change (the
        reader's selected sequence of a directory-set fileset changing)
        still points at the same MAS field triplet by *identity*, just
        at a different on-disk file -- unlike a
        rewired ``br``/``bt``/``bp`` port (:meth:`TracerNode.
        _adopt_files`'s identity-key change), this is not an
        identity-defining edit and must not tear the mapfl subprocess
        down and rebuild it.

        Mirrors :meth:`set_base_params`: normalizes, no-ops when
        unchanged, stores the new paths, and -- only when a subprocess
        is already built -- pushes them onto the live handle via
        ``TracerMP.load_fields`` (verified: it only stores the paths
        and marks the tracer stale; the *next* :meth:`call` actually
        reads the new files).

        Raises
        ------
        EngineError
            If the live handle rejects the new paths (e.g. a missing
            file: ``TracerMP.load_fields`` raises ``FileNotFoundError``).
        """
        br_s, bt_s, bp_s = os.fspath(br), os.fspath(bt), os.fspath(bp)
        if (br_s, bt_s, bp_s) == (self._br, self._bt, self._bp):
            return
        self._br, self._bt, self._bp = br_s, bt_s, bp_s
        if self._tracer is not None:
            try:
                self._tracer.load_fields(br_s, bt_s, bp_s)
            except Exception as exc:  # noqa: BLE001 -- engine boundary
                raise EngineError(
                    f"cannot swap the mapfl tracer's field paths: {exc}"
                ) from exc

    @property
    def tracer(self) -> Any:
        """The underlying ``TracerMP`` subprocess handle (built engines
        only; None otherwise).  Exposed for engine-composing consumers
        (the Trace Multi Domain materializer borrows both tracers'
        subprocesses via :func:`trace_multi_domain`)."""
        return self._tracer

    @property
    def timeout(self) -> float | None:
        """The live handle's ``_timeout``, in seconds; ``None`` before
        :meth:`build`."""
        if self._tracer is None:
            return None
        return self._tracer._timeout

    def set_base_params(self, mapfl_params: Mapping[str, Any]) -> None:
        """Replace the base sparse mapfl overrides.

        The Tracer node's parameter section *is* the mapfl dict
        (SCHEMA, Generators > Tracer): its evaluate pushes the current
        forwarded overrides here, so every subsequent call runs with
        ``DEFAULT_PARAMS ∪ base ∪ call``.  No subprocess restart is
        needed — parameters apply per call (:meth:`_apply_params`).

        Raises
        ------
        EngineError
            If ``mapfl_params`` contains a key mapfl does not define.
        """
        base = dict(mapfl_params) if mapfl_params else {}
        self._check_mapfl_keys(base)
        if base == self._base:
            return
        old_base, self._base = self._base, base
        if self._tracer is not None:
            # Push the new base onto the live subprocess: dropped keys
            # reset to the mapfl default, new/changed keys apply; keys
            # under a per-call override (self._applied) are left to the
            # next call's reconciliation.
            for key in old_base:
                if key not in base and key not in self._applied:
                    self._tracer[key] = MAPFL_DEFAULTS[key]
            for key, value in base.items():
                if key not in self._applied:
                    self._tracer[key] = value

    def domain_radii(self) -> tuple[float, float]:
        """The base mapfl domain's inner/outer radii, in PSI_rsun.

        Reads ``domain_r_min_`` / ``domain_r_max_`` from the base
        sparse overrides (:meth:`set_base_params`), falling back to
        :data:`MAPFL_DEFAULTS` -- a read of the Tracer node's mapfl
        dict, not a live subprocess query.  The trace materializers use
        this to derive their polarity-boundary params' derived defaults
        (SCHEMA, derived defaults).
        """
        return (
            float(self._base.get("domain_r_min_", MAPFL_DEFAULTS["domain_r_min_"])),
            float(self._base.get("domain_r_max_", MAPFL_DEFAULTS["domain_r_max_"])),
        )

    def set_mesh_radii(self, lo: float | None, hi: float | None = None) -> None:
        """Record the field mesh's radial extent, in PSI_rsun.

        ``set_mesh_radii(None)`` clears it.  The value only feeds
        :meth:`boundary_radii`; the mapfl domain (:meth:`domain_radii`)
        is untouched.
        """
        if lo is None or hi is None:
            self._mesh_radii = None
        else:
            self._mesh_radii = (float(lo), float(hi))

    def mesh_radii(self) -> tuple[float, float] | None:
        """The recorded mesh radial extent in PSI_rsun, or None."""
        return self._mesh_radii

    def boundary_radii(self) -> tuple[float, float]:
        """Default polarity-boundary radii, in PSI_rsun: the base domain
        clamped to the mesh extent -- ``(max(domain_r_min, mesh_lo),
        min(domain_r_max, mesh_hi))`` -- or :meth:`domain_radii` when
        no mesh radii are known."""
        lo, hi = self.domain_radii()
        if self._mesh_radii is None:
            return (lo, hi)
        mesh_lo, mesh_hi = self._mesh_radii
        return (max(lo, mesh_lo), min(hi, mesh_hi))

    # -- lifecycle ---------------------------------------------------------

    def build(self) -> None:
        """Construct and connect the ``TracerMP`` subprocess.

        Idempotent: a second call on a built engine is a no-op.  If a
        kill is pending (:meth:`interrupt` ran since the last build),
        the killed subprocess is disposed first, then a fresh one is
        started — this is where a deferred kill's cleanup actually
        happens (module docstring, "Hard interrupt").

        Raises
        ------
        EngineError
            If the tracer cannot be constructed (e.g. a field file is
            missing) or the subprocess cannot start.
        """
        if self._kill_pending:
            self.dispose()
        if self._built:
            return
        try:
            tracer = TracerMP(
                br=self._br,
                bt=self._bt,
                bp=self._bp,
                timeout=tracer_timeout(),
                **self._base,
            )
            tracer.connect()
        except Exception as exc:  # noqa: BLE001 -- engine boundary
            raise EngineError(f"cannot start the mapfl tracer: {exc}") from exc
        # Close this process's copy of the child pipe end (the
        # subprocess holds its own duplicate).  While the parent keeps
        # it open, a killed subprocess never EOFs the pipe, so an
        # in-flight trace wait sleeps out mapflpy's full timeout
        # instead of failing at the kill; with it closed the wait wakes
        # immediately.  Connection.close is idempotent, so TracerMP's
        # own disconnect (which closes it again) is unaffected.
        child = getattr(tracer, "_child", None)
        if child is not None:
            with contextlib.suppress(OSError):  # pragma: no cover -- platform guard
                child.close()
        self._tracer = tracer
        self._applied = {}
        self._built = True
        _LIVE_ENGINES[id(self)] = self

    def _refresh_timeout(self) -> None:
        """Push the current ``tracer.timeout`` setting onto the live
        handle, if built.  A no-op before :meth:`build` -- the fresh
        value is applied there instead."""
        if self._tracer is not None:
            self._tracer._timeout = tracer_timeout()

    def dispose(self) -> None:
        """Shut the subprocess down.  Safe to call twice (and on a
        never-built engine)."""
        tracer, self._tracer = self._tracer, None
        self._applied = {}
        self._kill_pending = False
        self._built = False
        _LIVE_ENGINES.pop(id(self), None)
        if tracer is not None:
            with contextlib.suppress(Exception):  # best-effort teardown
                tracer.disconnect()

    def interrupt(self) -> None:
        """Hard-interrupt an in-flight trace: kill the subprocess.

        Kill-only, and safe from any thread (SCHEMA, Execution model:
        the scheduler may call this on the GUI thread while the worker
        is inside :meth:`call` on this same engine).  ``TracerMP.
        disconnect()`` — a message send plus ``process.join(timeout=5)``
        — would block *this* (the calling) thread, so it is not run
        here; only the child process is killed, and a flag is set so
        the worker's next :meth:`build` (via :meth:`call` or an
        explicit rebuild) disposes the killed subprocess and starts a
        fresh one before doing anything else.
        """
        tracer = self._tracer
        if tracer is not None:
            process = getattr(tracer, "_process", None)
            if process is not None:
                try:
                    process.kill()
                except Exception:  # noqa: BLE001 -- best-effort kill
                    with contextlib.suppress(Exception):
                        process.terminate()
        self._kill_pending = True

    # -- materialization ---------------------------------------------------

    def call(self, routine_name: str, **kwargs: Any) -> TraceBundle:
        """Trace field lines: ``'trace_fwd'`` / ``'trace_bwd'`` /
        ``'trace_fbwd'``.

        Parameters
        ----------
        routine_name : {'trace_fwd', 'trace_bwd', 'trace_fbwd'}
            The tracing direction (``trace_fbwd`` joins the forward and
            backward halves per launch point).
        **kwargs
            The routine's forwarded dictionary:

            - ``launch_points`` — an explicit ``(3, N)`` array (r in
              R_sun, t/p in radians); when omitted, points are
              generated from ``n`` / ``r``.
            - ``n`` (int) — launch-point count for the default lattice.
            - ``r`` (float or Quantity, R_sun) — launch radius for the
              default lattice.
            - ``buffer_size`` (int) — maximum steps per field line.
            - any :data:`MAPFL_DEFAULTS` key — a sparse mapfl override
              for this call.

        Returns
        -------
        TraceBundle
            The ``(M, 3, N)`` bundle plus per-point value arrays.

        Raises
        ------
        EngineError
            On an unknown routine or mapfl key, a malformed
            ``launch_points`` array, or a trace failure.
        """
        if routine_name not in ROUTINES:
            raise EngineError(
                f"tracer has no routine {routine_name!r}; expected one of {ROUTINES}"
            )
        launch_points = kwargs.pop("launch_points", None)
        n = kwargs.pop("n", None)
        r = kwargs.pop("r", None)
        buffer_size = kwargs.pop("buffer_size", None)
        self._check_mapfl_keys(kwargs)
        self.build()  # idempotent; also disposes a pending kill first
        try:
            self._refresh_timeout()
            tracer = self._tracer
            self._apply_params(tracer, kwargs)
            lps = self._launch_points(launch_points, n, r)
            buffer = (
                int(buffer_size) if buffer_size is not None else DEFAULT_BUFFER_SIZE
            )
            method = getattr(tracer, routine_name)
            traces = method(lps, buffer_size=buffer)
        except EngineError:
            raise
        except Exception as exc:  # noqa: BLE001 -- engine boundary
            raise EngineError(f"{routine_name} failed: {exc}") from exc
        return self._as_bundle(traces)

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _check_mapfl_keys(params: Mapping[str, Any]) -> None:
        unknown = set(params) - set(MAPFL_DEFAULTS)
        if unknown:
            raise EngineError(
                f"unknown mapfl parameter(s) {sorted(unknown)}; the legal "
                "keys are mapflpy's DEFAULT_PARAMS"
            )

    def _apply_params(self, tracer: Any, overrides: Mapping[str, Any]) -> None:
        """Make the tracer's effective params ``defaults ∪ base ∪ overrides``.

        Overrides applied by an earlier call that this call does not
        re-apply are reset to their base/default value, so identical
        call parameters always mean identical engine state (Rule 7).

        Parameters
        ----------
        tracer
            The live ``TracerMP`` handle to push onto -- the caller's
            local reference (:meth:`call`), not re-read from
            ``self._tracer`` (everything a call touches after
            :meth:`build` uses the one handle it captured).
        overrides : mapping
            This call's sparse mapfl overrides.
        """
        for key in self._applied:
            if key not in overrides:
                tracer[key] = self._base.get(key, MAPFL_DEFAULTS[key])
        for key, value in overrides.items():
            tracer[key] = value
        self._applied = dict(overrides)

    def _launch_points(self, launch_points: Any, n: Any, r: Any) -> np.ndarray:
        """Resolve the ``(3, N)`` launch-point array."""
        if launch_points is not None:
            if isinstance(launch_points, u.Quantity):
                launch_points = launch_points.value
            arr = np.asarray(launch_points, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] != 3:
                raise EngineError(
                    f"launch_points must have shape (3, N); got {arr.shape}"
                )
            return arr
        kwargs: dict[str, Any] = {}
        if n is not None:
            kwargs["n"] = int(n)
        if r is not None:
            kwargs["r"] = _to_float(r, u.R_sun, "launch radius")
        return np.asarray(fetch_default_launch_points(**kwargs), dtype=np.float64)

    def _as_bundle(self, traces: Any) -> TraceBundle:
        """Normalize a mapflpy ``Traces`` result to the (M, 3, N) form.

        mapflpy's geometry layout is ``(points, 3, lines)`` (the layout
        the first-generation app consumed); the library documentation
        also describes a ``(lines, points, 3)`` form.  Both are
        recognized — the per-line ``integral`` length disambiguates —
        and normalized to lines-first ``(M, 3, N)``.
        """
        geometry = np.asarray(traces.geometry)
        if geometry.ndim != 3:
            raise EngineError(
                f"trace geometry must be rank 3; got shape {geometry.shape}"
            )
        integral = getattr(traces, "integral", None)
        integral = None if integral is None else np.asarray(integral)
        if geometry.shape[1] == 3:
            lines_last = True
            if integral is not None and integral.ndim == 1:
                if integral.size == geometry.shape[2]:
                    lines_last = True
                elif integral.size == geometry.shape[0]:
                    lines_last = False
            bundle = np.transpose(geometry, (2, 1, 0)) if lines_last else geometry
        elif geometry.shape[2] == 3:
            bundle = np.transpose(geometry, (0, 2, 1))
        else:
            raise EngineError(
                f"trace geometry has no coordinate axis of size 3; got "
                f"shape {geometry.shape}"
            )
        bundle = np.ascontiguousarray(bundle)
        values: dict[str, np.ndarray] = {}
        if integral is not None and integral.shape == (bundle.shape[0],):
            values["integral"] = np.ascontiguousarray(
                np.repeat(integral[:, None], bundle.shape[2], axis=1)
            )
        return TraceBundle(bundle, values)

    def __repr__(self) -> str:
        return (
            f"<TracerEngine br={self._br!r} bt={self._bt!r} bp={self._bp!r} "
            f"built={self._built}>"
        )


# ---------------------------------------------------------------------------
# Inter-domain tracing over two engines
# ---------------------------------------------------------------------------


def trace_multi_domain(
    cor: TracerEngine,
    hel: TracerEngine,
    *,
    launch_points: Any = None,
    n: Any = None,
    r: Any = None,
    buffer_size: Any = None,
    maxiter: Any = None,
    r_interface: Any = None,
    helio_shift: Any = None,
    rtol: Any = None,
) -> TraceBundle:
    """Trace across the coronal/heliospheric interface, borrowing the
    two engines' subprocesses.

    Wraps :func:`mapflpy.scripts._inter_domain_tracing` per SCHEMA: the
    Trace Multi Domain materializer requires two wired Tracer
    generators (one per domain) — each domain's field files and mapfl
    params live on its own Tracer; this call holds only the
    coordination parameters.  Both engines are built on demand.

    Parameters
    ----------
    cor, hel : TracerEngine
        The coronal- and heliospheric-domain engines.
    launch_points : array-like, optional
        An explicit ``(3, N)`` launch-point array (r in R_sun, t/p in
        radians); when omitted, points are generated from ``n`` / ``r``.
    n, r : int / float or Quantity, optional
        Default-lattice count and radius (used only when
        ``launch_points`` is omitted).
    buffer_size, maxiter, r_interface, helio_shift, rtol : optional
        Coordination parameters, forwarded when given (mapflpy keeps
        its own defaults otherwise).

    Returns
    -------
    TraceBundle
        The joined traces as an ``(M, 3, N)`` bundle (N is the longest
        trace; shorter traces are NaN-padded) with the per-line
        ``to_boundary`` / ``recross`` flags broadcast per point.

    Raises
    ------
    EngineError
        On malformed launch points or a tracing failure.
    """
    for engine in (cor, hel):
        if not engine.built:
            engine.build()
    for engine in (cor, hel):
        engine._refresh_timeout()
    lps = cor._launch_points(launch_points, n, r)
    kwargs: dict[str, Any] = {}
    if buffer_size is not None:
        kwargs["buffer_size"] = int(buffer_size)
    if maxiter is not None:
        kwargs["maxiter"] = int(maxiter)
    if r_interface is not None:
        kwargs["r_interface"] = _to_float(r_interface, u.R_sun, "r_interface")
    if helio_shift is not None:
        kwargs["helio_shift"] = _to_float(helio_shift, u.rad, "helio_shift")
    if rtol is not None:
        kwargs["rtol"] = float(rtol)
    try:
        traces, to_boundary, recross = _inter_domain_tracing(
            cor.tracer, hel.tracer, launch_points=lps, **kwargs
        )
    except Exception as exc:  # noqa: BLE001 -- engine boundary
        raise EngineError(f"inter-domain trace failed: {exc}") from exc

    arrays = [np.asarray(trace, dtype=np.float64) for trace in traces]
    for i, arr in enumerate(arrays):
        if arr.ndim != 2 or arr.shape[0] != 3:
            raise EngineError(
                f"inter-domain trace {i} has shape {arr.shape}; expected (3, M_i)"
            )
    n_lines = len(arrays)
    n_points = max((arr.shape[1] for arr in arrays), default=0)
    bundle = np.full((n_lines, 3, n_points), np.nan, dtype=np.float64)
    for i, arr in enumerate(arrays):
        bundle[i, :, : arr.shape[1]] = arr
    values = {
        "to_boundary": np.repeat(
            np.asarray(to_boundary, dtype=bool)[:, None], n_points, axis=1
        ),
        "recross": np.repeat(
            np.asarray(recross, dtype=bool)[:, None], n_points, axis=1
        ),
    }
    return TraceBundle(bundle, values)


# ---------------------------------------------------------------------------
# Value-array helpers (the trace materializers' `values` choice)
# ---------------------------------------------------------------------------


def fieldline_polarity(
    br_path: str, bundle: np.ndarray, r0: float, r1: float, *, atol: float
) -> np.ndarray:
    """Per-line open/closed polarity from a traced ``(M, 3, N)`` bundle.

    Wraps :func:`mapflpy.utils.get_fieldline_polarity`, converting the
    FieldLines-convention bundle to mapflpy's own ``(points, 3, lines)``
    geometry layout (the inverse of :meth:`TracerEngine._as_bundle`'s
    normalization); mapflpy derives each line's endpoints from the
    geometry itself (a NaN buffer tail is tolerated).  ``mapflpy.utils``
    is imported lazily, here, rather than relying on the module-level
    ``mapflpy`` import at the top of this file, so this call stays a
    stubable monkeypatch seam for tests.

    Parameters
    ----------
    br_path : str
        The Br field file mapflpy interpolates against for open field
        lines' boundary sign.
    bundle : numpy.ndarray
        The ``(M, 3, N)`` coordinate bundle (FieldLines convention).
    r0, r1 : float
        The inner/outer domain radii, PSI_rsun (the Br file's own
        radial coordinate).
    atol : float
        Absolute tolerance forwarded to mapflpy's endpoint-radius
        ``numpy.isclose`` comparison.

    Returns
    -------
    numpy.ndarray
        ``Polarity``-valued, cast to ``int8``; shape ``(M,)``.

    Raises
    ------
    EngineError
        If the underlying mapflpy call fails.
    """
    import mapflpy.utils as mapflpy_utils

    geometry = np.transpose(np.asarray(bundle, dtype=np.float64), (2, 1, 0))
    try:
        polarity = mapflpy_utils.get_fieldline_polarity(
            r0, r1, br_path, geometry, atol=atol
        )
    except Exception as exc:  # noqa: BLE001 -- engine boundary
        raise EngineError(f"fieldline polarity: {exc}") from exc
    return np.asarray(polarity).astype(np.int8)


def bundle_lengths(bundle: np.ndarray) -> np.ndarray:
    """Per-line arc length, in R_sun, from a ``(M, 3, N)`` (r, t, p)
    coordinate bundle.

    Converts each line's points to cartesian and sums the lengths of
    its consecutive finite segments; a NaN buffer tail (past the
    traced length, either endpoint) contributes nothing.  This is the
    ``length`` value array used when the engine result carries no
    ``integral`` (the multi-domain trace) -- single-domain traces use
    mapflpy's own ``integral`` instead (the field-aligned length by
    mapflpy convention).

    Returns
    -------
    numpy.ndarray
        Shape ``(M,)``.
    """
    bundle = np.asarray(bundle, dtype=np.float64)
    x, y, z = rtp_to_xyz(np.moveaxis(bundle, 1, 0))
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    seg_ok = finite[:, :-1] & finite[:, 1:]
    dx = np.diff(x, axis=1)
    dy = np.diff(y, axis=1)
    dz = np.diff(z, axis=1)
    seg_len = np.where(seg_ok, np.sqrt(dx**2 + dy**2 + dz**2), 0.0)
    return np.sum(seg_len, axis=1)
