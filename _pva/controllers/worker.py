"""The evaluation worker: scheduling logic + the thin QThread wrapper.

SCHEMA ("Execution model"): the GUI thread never evaluates — all node
evaluation runs on a single dedicated worker thread, single-flight, with
node-boundary supersede (plus declared hard interrupt), edit coalescing
(at most one pass per triggering batch), and per-demand-root commits
queued back to the GUI thread.

Split by design constraint: **every scheduling decision lives in**
:class:`EvaluationScheduler`, a plain-Python class that runs fully
synchronously and is testable without threads or an event loop (this
environment cannot run Qt event loops headless).
:class:`EvaluationWorker` is the thin :class:`~PySide6.QtCore.QObject`
that hosts a scheduler on a ``QThread`` (moveToThread pattern) and
translates its plain hooks into queued Qt signals — it makes no
decision of its own.

Models touched on the GUI thread only
--------------------------------------
:class:`EvaluationScheduler` never imports or calls a model method: it
reports **plain data** through its hooks (``on_node_state`` gets
``(node_id, action)`` where ``action`` is ``'pending'`` / ``'started'`` /
``'clear'`` / ``'refresh'``; ``on_log`` gets a :class:`~_pva.models.terminal.
LogRecord`; ``on_metrics`` gets ``(PassResult, Graph, cache_hit_ids)``;
``on_pass_completed`` gets ``(PassResult, roots)``;
``on_export_completed`` gets ``(exporter_id, written_paths)``).  What used to be
the scheduler's own ``_apply``-time model mutation
(``NodeModel.set_runtime_state`` / ``MetricsModel.update_from_pass`` /
``TerminalModel.append``, all previously called from *this*, the
worker thread) now happens in
:class:`~_pva.controllers.dispatch.PassDispatch`, on the GUI
thread, after each hook's plain data crosses as a queued Qt signal.
This module hosts the *data*; the model application lives beside
:class:`~_pva.controllers.dispatch.PassDispatch`.

Auto exports
------------
An Exporter with Auto Export on and its input connected is a demand
root in every pass, together with its input's producer.  After each
pass the drain loop writes every such exporter that was dirty when the
pass began (:meth:`EvaluationScheduler._write_auto_exports`): an
upstream change, an edit to its own rows or a session load (nodes start
dirty).  A pass with nothing changed writes nothing.
The write runs on the worker thread, through the same logging and
``on_export_completed`` relay as the export button.

Coalescing
------------
The fix lives entirely in :class:`~_pva.controllers.dispatch.
PassDispatch` (a per-tick frame latch on the GUI side): rapid
successive ``request_pass()`` calls from one dirty walk coalesce into
at most one queued ``requestPass`` slot invocation, stamped with a
generation counter that increments once per *fired* tick -- so under
the current dispatch, every request that actually reaches the worker
already carries a fresh, never-repeated generation, and
:meth:`EvaluationScheduler.request_pass`'s optional ``generation``
check (skip a request whose generation is not newer than the
most-recently-*started* pass's) never actually trips in normal
operation.  It exists as **defense in depth** only: a safety net
against a request somehow reaching the worker stamped with a
generation an already-started pass has already covered (a
misbehaving future caller, a test replaying stamped requests
directly), not a mechanism this dispatch relies on to catch anything
today.  ``generation`` is only ever supplied by :class:`PassDispatch`;
every other caller (tests, ``evaluate_now`` / ``evaluate_many``,
mid-pass supersede requests) omits it and always runs, unchanged from
before.

Node runtime states
-------------------
Base ``Graph.evaluate`` reports each node that is about to compute
through its ``on_node_start`` hook; the scheduler relays that as the
``'started'`` action (a node's computation began -- relayed like
``'pending'``, and followed by ``'clear'`` / ``'refresh'`` as the result
is applied).  Separately the scheduler uses **pending marks**: at pass
start every dirty node in the demanded closure (roots + their
ancestors) is marked ``'pending'`` (reported as the ``'pending'``
action); marks are cleared as the pass result is
applied, leaving clean / error badges per base flags.  A visible Plot
root that a superseded (or failed-upstream) pass did not commit keeps a
``'pending'`` mark — its actor awaits recommit — unless it errored.
The settle invariant that keeps this mark from sticking forever: a
pass settles the runtime mark of **every node it touched**, not only
the nodes it marked at its own start — ``_apply`` additionally clears
the mark of every root that resolves this pass, committed or failed,
even a clean cache-hit root never in this pass's ``marked`` list (see
``_apply``'s docstring).

Hard interrupt
--------------
On supersede the currently executing node runs to completion by
default.  An engine that declares ``supports_interrupt`` (only the
tracer does — its subprocess is killed) is hard-interrupted via
:meth:`EvaluationScheduler.interrupt_current`, but **only while its
generator is identity-dirty** — the engine is already scheduled for
dispose-and-rebuild (a repointed file, a rewired identity port), so
the kill costs nothing that was not already lost.  A supersede caused
by any other edit (a trace materializer's ``n`` / ``r`` /
``buffer_size``, a mapfl param — applied per call without a restart)
leaves the subprocess alive: the stale trace runs to completion, its
result is discarded at the node boundary, and the fresh pass re-traces
on the same live engine instead of paying a subprocess restart and
field reload.  Because the base seam cannot name the executing node
(above), ``interrupt_current`` considers every *built*,
interrupt-declaring engine among the pass's demanded generators: under
single-flight at most one engine call is actually in flight, and the
tracer engine reconnects on its next call, so an extra kill is
harmless by construction.  The built-engine peek reads the private
``GeneratorNode._engine`` slot — the public ``engine`` property builds
eagerly, which an interrupt path must never do; this is a deliberate,
documented reach.  ``interrupt()`` itself is kill-only: it does not
dispose synchronously (``engine.built`` stays True right after the
call), cleanup happens on the worker's next build/call.

Cross-thread scheduler state
-------------------------------
``_demanded`` (the current pass's demanded-node set) is written on the
worker thread (:meth:`_run_pass`) and read on **any** thread
(:meth:`interrupt_current`, reachable from the GUI-thread
``supersede()``/``mark_supersede()`` direct call) while the worker may
be concurrently replacing it for the next pass.  A small
``threading.Lock`` guards the swap/iterate.
"""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Callable, Iterable

from PySide6.QtCore import QObject, QThread, Signal, Slot

from ..base.errors import EvaluationError, PvaError, ValidationError
from ..base.features import sonification_enabled
from ..base.graph import Graph, PassResult
from ..base.nodes.abc import GeneratorNode, Node
from ..base.nodes.leaves import CameraNode, ExporterNode, PlotNode
from ..base.nodes.plotter import PlotterNode
from ..base.nodes.sonification import SpeakerNode
from ..models.payload import summarize_payload
from ..models.terminal import LogRecord
from .abc import chain_callbacks

__all__ = ["EvaluationScheduler", "EvaluationWorker"]


class EvaluationScheduler:
    """Single-flight pass scheduling over one base :class:`Graph`.

    The worker-side controller: it drives ``Graph.evaluate`` on base
    directly (GUI edits go through the GraphModel; the worker does not),
    computes demand roots, coalesces triggers, supersedes at node
    boundaries, and reports each :class:`PassResult` (and the plain
    node-state / log / metrics data derived from it) through its plain
    hooks.  It touches **no model** -- every hook payload is plain
    data, applied to models by :class:`~_pva.controllers.dispatch.
    PassDispatch` on the GUI thread.

    Parameters
    ----------
    graph : Graph
        The base graph to evaluate (the same object the GraphModel
        wraps).
    commit : callable, optional
        ``commit(root_id, payload)`` — invoked once per demand root
        whose pull completed, in root order (``PassDispatch`` routes it
        to ``viewport.execute_spec`` for RenderSpecs, honoring their
        ``.visible``).  A superseded pass still commits the roots it
        completed (progressive per-root commits, SCHEMA).
    evaluate : callable, optional
        Test seam: replaces ``graph.evaluate``; same signature
        ``evaluate(roots, cancel=..., on_payload=..., on_node_start=...) ->
        PassResult``.

    Attributes
    ----------
    on_pass_completed : callable or None
        Plain hook ``(result: PassResult, roots: tuple[int, ...])``
        fired after each pass is applied (a serialization point for
        pass-completion consumers; the QObject wrapper chains a signal
        here).
    on_node_state : callable or None
        Plain hook ``(node_id, action)`` fired whenever the scheduler
        wants a node's displayed state changed; ``action`` is
        ``'pending'`` (install the runtime override), ``'started'``
        (the node's computation began), ``'clear'``
        (drop it, falling back to the derived base state), or
        ``'refresh'`` (re-derive the badge, override untouched).
    on_log : callable or None
        Plain hook ``(record: LogRecord)`` fired for a failure record
        (a pass's per-node failure, an export failure/success).
    on_metrics : callable or None
        Plain hook ``(result, graph, cache_hit_ids)`` fired once per
        applied pass.
    on_export_completed : callable or None
        Plain hook ``(exporter_id, paths)`` fired after a successful
        export that wrote files (``paths`` are the written file paths);
        never fired for a failed export.
    """

    def __init__(
        self,
        graph: Graph,
        commit: Callable[[int, object], None] | None = None,
        evaluate: (Callable[..., PassResult] | None) = None,
    ) -> None:
        self._graph = graph
        self.commit = commit
        self._evaluate_override = evaluate
        self.on_pass_completed: Callable[[PassResult, tuple[int, ...]], None] | None = (
            None
        )
        self.on_node_state: Callable[[int, str], None] | None = None
        self.on_log: Callable[[LogRecord], None] | None = None
        self.on_metrics: Callable[[PassResult, Graph, frozenset[int]], None] | None = (
            None
        )
        self.on_export_completed: Callable[[int, tuple[str, ...]], None] | None = None
        self._one_shots: list[int] = []
        self._pending = False
        self._pending_gen: int | None = None
        self._last_pass_start_gen = -1
        self._running = False  # the drain loop is active
        self._manual_export: int | None = None  # exporter a press is handling
        self._auto_export_due: list[int] = []  # auto exporters dirty at pass start
        self._in_pass = False  # Graph.evaluate is executing right now
        self._cancelled = False
        self._demanded: set[int] = set()
        self._demanded_lock = threading.Lock()

    # -- introspection -----------------------------------------------------

    @property
    def graph(self) -> Graph:
        """The base graph currently evaluated."""
        return self._graph

    @property
    def running(self) -> bool:
        """True while a pass (or its queued follower) is in flight."""
        return self._running

    def rebind(self, graph: Graph) -> None:
        """Point the scheduler at a replacement graph (session load).

        Clears queued one-shots and flags; any custom ``evaluate`` seam
        is dropped in favor of the new graph's own ``evaluate``.  Runs
        on the worker thread via :meth:`EvaluationWorker.rebind`'s
        queued slot -- never called directly from the GUI thread,
        which would race a pass already queued on the old graph.
        """
        self._graph = graph
        self._evaluate_override = None
        self._one_shots.clear()
        self._pending = False
        self._pending_gen = None
        self._last_pass_start_gen = -1
        self._cancelled = False
        with self._demanded_lock:
            self._demanded = set()

    # -- demand roots ------------------------------------------------------

    def demand_roots(self) -> list[int]:
        """The current demand roots, in graph order then one-shot order.

        Per SCHEMA "Invalidation and evaluation" / "Plotter": a visible
        Plot node (show toggle on) **wired into a Plotter's ``scene``
        port** (render-only otherwise -- SCHEMA, Leaves), each active
        Camera node **wired into a Plotter with at least one connected
        producer port** (its pull evaluates exactly those ports'
        chains), each active Speaker with its input connected (no
        Plotter needed; only while the sonification feature is on, since
        otherwise nothing plays the audio), an Exporter with Auto Export
        on and its input
        connected plus that input's producer (so the producer's payload
        is a root payload for the write), and the queued one-shot
        roots (evaluate-now presses, export pulls).  Duplicates keep
        their first occurrence.  The one-shot queue is *not* consumed
        here -- snapshotting/consuming happens at pass start.
        """
        roots: list[int] = []
        seen: set[int] = set()
        for node in self._graph.nodes():
            wanted = False
            if isinstance(node, PlotNode):
                wanted = node.visible and self._wired_to_plotter(node.id)
            elif isinstance(node, CameraNode):
                wanted = (
                    node.active
                    and bool(self._graph.producers(node.id))
                    and self._wired_to_plotter(node.id)
                )
            elif isinstance(node, SpeakerNode):
                wanted = (
                    sonification_enabled()
                    and node.active
                    and bool(self._graph.producers(node.id))
                )
            elif isinstance(node, ExporterNode):
                producers = self._graph.producers(node.id)
                wanted = node.auto and bool(producers)
                if wanted and producers[0].src not in seen:
                    # The exporter first, then its producer.
                    seen.add(node.id)
                    roots.append(node.id)
                    seen.add(producers[0].src)
                    roots.append(producers[0].src)
                    continue
            if wanted and node.id not in seen:
                seen.add(node.id)
                roots.append(node.id)
        for nid in self._one_shots:
            if nid not in seen and nid in self._graph:
                seen.add(nid)
                roots.append(nid)
        return roots

    def _wired_to_plotter(self, node_id: int) -> bool:
        """True iff ``node_id``'s output reaches a Plotter's ``scene``
        port (a Plot/Camera renders only once wired in, SCHEMA §
        Plotter)."""
        for edge in self._graph.consumers(node_id):
            if edge.port != "scene" or edge.src_port is not None:
                continue
            if edge.dst in self._graph and isinstance(
                self._graph.node(edge.dst), PlotterNode
            ):
                return True
        return False

    def evaluate_now(self, node_id: int) -> None:
        """Queue a one-shot demand root for ``node_id`` (the parameter
        pane's evaluate-now press) and request a pass.  The root lasts
        exactly one pass."""
        self._one_shots.append(int(node_id))
        self.request_pass()

    def evaluate_many(self, ids: Iterable[int]) -> None:
        """Queue one-shot demand roots for every id in ``ids`` and
        request exactly **one** pass -- the Evaluate action over a
        multi-node selection, instead of one
        :meth:`evaluate_now` (and one pass) per selected id."""
        self._one_shots.extend(int(nid) for nid in ids)
        self.request_pass()

    # -- triggering (coalescing + supersede) -------------------------------

    def request_pass(self, generation: int | None = None) -> None:
        """Trigger an evaluation pass, coalescing and superseding.

        Coalescing: a single pending flag absorbs every trigger — at
        most one pass is queued behind the running one, no matter how
        many requests arrive (SCHEMA: at most one pass per triggering
        batch/frame).  Supersede: a request arriving while a pass is
        actually executing sets the cancel flag the base pass polls
        between nodes and hard-interrupts declared engines
        (:meth:`interrupt_current`); the fresh pass then starts from the
        accumulated dirty state.  When idle, the pass runs immediately
        (synchronously) — on the threaded wrapper this method executes
        on the worker thread via a queued slot.

        ``generation`` (see the module docstring): when given and no pass
        is currently running, a request whose generation is not newer
        than the generation of the most recently *started* pass is
        skipped outright -- that pass already reflects every edit
        stamped at or before its own generation, so running again would
        only re-evaluate a demand closure with nothing new in it.  Only
        :class:`~_pva.controllers.dispatch.PassDispatch` supplies a
        generation; every other caller always runs.
        """
        if (
            generation is not None
            and not self._running
            and generation <= self._last_pass_start_gen
        ):
            return
        self._pending = True
        if generation is not None:
            self._pending_gen = (
                generation
                if self._pending_gen is None
                else max(self._pending_gen, generation)
            )
        if self._running:
            if self._in_pass:
                self._cancelled = True
                self.interrupt_current()
            return
        self._drain()

    def mark_supersede(self) -> None:
        """Flag-only supersede, safe to call from any thread: cancel the
        executing pass (and hard-interrupt declared engines) without
        queueing a new one.  No-op while no pass is executing."""
        if self._in_pass:
            self._cancelled = True
            self.interrupt_current()

    def interrupt_current(self) -> None:
        """Hard-interrupt the in-flight engine call, where declared
        **and already doomed**.

        Interrupts every built engine that declares
        ``supports_interrupt`` among the demanded generators of the
        executing pass whose generator is **identity-dirty** — the
        engine is scheduled for dispose-and-rebuild anyway, so killing
        it loses nothing.  Only the tracer declares it — its subprocess
        is killed and the node stays dirty; the next call rebuilds.  A
        generator that is *not* identity-dirty keeps its subprocess: a
        superseded trace runs to completion and the fresh pass reuses
        the live engine (see the module docstring).

        May be called from any thread (``mark_supersede`` is the
        cross-thread entry point); ``_demanded`` is read under a lock
        since the worker thread may be concurrently replacing it for
        the next pass.
        """
        with self._demanded_lock:
            demanded = set(self._demanded)
        candidates: list[Node] = [
            self._graph.node(nid) for nid in demanded if nid in self._graph
        ]
        for node in candidates:
            if not isinstance(node, GeneratorNode):
                continue
            if not node.identity_dirty:
                continue
            engine = getattr(node, "_engine", None)  # peek: never builds
            if engine is not None and engine.built and type(engine).supports_interrupt:
                engine.interrupt()

    def force_interrupt_all(self) -> None:
        """Hard-interrupt every built, interrupt-declaring engine in
        the graph, regardless of identity-dirtiness (unlike
        :meth:`interrupt_current`, which spares a live, non-identity-
        dirty engine so a superseded trace can finish and be reused).

        For shutdown only (``PvaCore.shutdown``): a window close is
        not an edit and must never hang indefinitely
        behind a long-running node."""
        for node in self._graph.nodes():
            if not isinstance(node, GeneratorNode):
                continue
            engine = getattr(node, "_engine", None)  # peek: never builds
            if engine is not None and engine.built and type(engine).supports_interrupt:
                engine.interrupt()

    # -- the drain loop ----------------------------------------------------

    def _drain(self) -> PassResult | None:
        """Run passes until the pending flag stays clear; returns the
        **first** pass's result (the export path reads it).  After each
        pass, the auto exporters that were dirty when that pass began
        write their files (:meth:`_write_auto_exports`)."""
        first: PassResult | None = None
        self._running = True
        try:
            while self._pending:
                self._pending = False
                gen = self._pending_gen
                self._pending_gen = None
                result = self._run_pass(gen)
                self._write_auto_exports(result)
                if first is None:
                    first = result
        finally:
            self._running = False
        return first

    def _run_pass(self, generation: int | None = None) -> PassResult | None:
        """One pass: snapshot roots, mark pending, evaluate, apply."""
        roots = self.demand_roots()
        self._auto_export_due = [
            rid
            for rid in roots
            if isinstance(self._graph.node(rid), ExporterNode)
            and self._graph.node(rid).auto
            and self._graph.node(rid).dirty
        ]
        self._one_shots.clear()  # one-shots last a single pass
        if not roots:
            return None
        if generation is not None:
            self._last_pass_start_gen = generation
        self._cancelled = False
        demanded: set[int] = set(roots)
        for rid in roots:
            demanded |= self._graph.ancestors(rid)
        with self._demanded_lock:
            self._demanded = demanded
        cached_roots = {
            rid
            for rid in roots
            if not self._graph.node(rid).dirty and self._graph.node(rid).has_cache
        }
        marked: list[int] = []
        for nid in demanded:
            if self._graph.node(nid).dirty:
                self._notify_state(nid, "pending")
                marked.append(nid)
        evaluate = self._evaluate_override or self._graph.evaluate
        collected: dict[int, object] = {}
        collected_files: dict[int, object] = {}

        def _collect(nid: int, payload: object) -> None:
            # A node whose description itself is broken is left out of
            # ``collected`` entirely (rather than mapped to ``None``,
            # which means "no components offered") -- a summarizing bug
            # must never read as "this node's wiring lost its
            # components" to the stale-component-edge prune.
            try:
                summary = summarize_payload(payload)
                note = (
                    getattr(self._graph.node(nid), "last_time_step", None)
                    if nid in self._graph
                    else None
                )
                if summary is not None and note is not None:
                    summary = dataclasses.replace(
                        summary, caption=f"{summary.caption} · {note.short()}"
                    )
                collected[nid] = summary
            except Exception as exc:  # noqa: BLE001 -- the closure must be total
                self._notify_log(
                    LogRecord(
                        "error",
                        nid,
                        self._title_for(nid),
                        f"payload summary failed: {exc}",
                    )
                )
            try:
                node = self._graph.node(nid) if nid in self._graph else None
                used = getattr(node, "used_files", None)
                if callable(used):
                    collected_files[nid] = tuple(used())
            except Exception as exc:  # noqa: BLE001 -- the closure must be total
                self._notify_log(
                    LogRecord(
                        "error",
                        nid,
                        self._title_for(nid),
                        f"files in use failed: {exc}",
                    )
                )

        self._in_pass = True
        try:
            result = evaluate(
                roots,
                cancel=self._poll_cancel,
                on_payload=_collect,
                on_node_start=lambda nid: self._notify_state(nid, "started"),
            )
        finally:
            self._in_pass = False
        result.summaries.update(collected)
        result.files.update(collected_files)
        self._apply(result, roots, marked, cached_roots)
        return result

    def _poll_cancel(self) -> bool:
        return self._cancelled

    # -- pass-result application (plain data only) --------------------------

    def _apply(
        self,
        result: PassResult,
        roots: list[int],
        marked: Iterable[int],
        cached_roots: set[int],
    ) -> None:
        """Report one :class:`PassResult` through the plain hooks.

        The settle invariant: a pass settles the runtime mark of every
        node it touched.  Order: a ``'clear'`` action for every node
        marked at pass start (badges re-derive from base flags), a
        ``'refresh'`` action for every evaluated/failed/skipped node,
        failures reported as log records (one per failed node), then
        per root in order — a root that resolved (committed or failed)
        reports ``'clear'`` **before** the commit callback fires, so
        the viewport's un-dim and its fresh actor arrive together (Qt's
        queued delivery preserves emission order on the GUI side); a
        previously re-marked Plot is thus un-marked the moment a later
        pass actually commits or fails it (clearing is what lets the
        error badge win over a stale pending override,
        ``NodeModel._derive_badge``).  An uncommitted, unfailed visible
        Plot root (canceled/skipped) reports ``'pending'`` again
        (actor awaits recommit) unless it errored.  Every evaluated
        Spacecraft Read node's ``last_warnings`` (``SpacecraftReadNode``,
        duck-typed -- empty for every other node) reports one warning log
        record per warning.  Metrics report once, then the completion
        hook.
        """
        for nid in marked:
            self._notify_state(nid, "clear")
        for nid in list(result.evaluated) + list(result.failed) + list(result.skipped):
            self._notify_state(nid, "refresh")
        for nid, message in result.failed.items():
            self._notify_log(LogRecord("error", nid, self._title_for(nid), message))
        for nid in result.evaluated:
            if nid not in self._graph:
                continue
            for message in getattr(self._graph.node(nid), "last_warnings", ()):
                self._notify_log(
                    LogRecord("warning", nid, self._title_for(nid), message)
                )
        cache_hit_ids: set[int] = set()
        for root in roots:
            if root in result.root_payloads:
                self._notify_state(root, "clear")
                if self.commit is not None:
                    self.commit(root, result.root_payloads[root])
            elif root in result.failed:
                self._notify_state(root, "clear")
            elif root in self._graph:
                node = self._graph.node(root)
                if isinstance(node, PlotNode) and node.visible and node.error is None:
                    self._notify_state(root, "pending")
        for rid in cached_roots:
            if rid in result.root_payloads and rid not in result.evaluated:
                cache_hit_ids.add(rid)
        if self.on_metrics is not None:
            self.on_metrics(result, self._graph, frozenset(cache_hit_ids))
        if self.on_pass_completed is not None:
            self.on_pass_completed(result, tuple(roots))

    # -- export ------------------------------------------------------------

    def run_export(self, node_id: int, viewport: object | None = None) -> str | None:
        """One export press: pull the Exporter's input, then write.

        The Exporter (and its ``x`` producer, when connected) are queued
        as one-shot demand roots and a pass runs; the producer's root
        payload is then handed to
        :meth:`~_pva.base.nodes.leaves.ExporterNode.perform_export`
        with the viewport reference (screenshot/movie kinds -- deferred:
        needs the viewport).
        The files read by the Exporter's ancestors
        (:meth:`~_pva.base.graph.Graph.files_read_upstream`) are passed
        as the protected set, so an export never overwrites its own
        source.  The written path (or echoed value) reports as an info
        log record and is returned; the written paths then go out
        through :attr:`on_export_completed` (the GUI side invalidates
        their readers); failures report as an error record, fire no
        completion hook, and return ``None``.  An auto Exporter that a
        press is handling is written by the press alone.  Runs on the
        worker thread; the log record is plain data reported through
        :attr:`on_log`, never appended to a model here.
        """

        def _pull_and_export() -> tuple[ExporterNode, object | None]:
            if self._running:
                raise ValidationError(
                    "export cannot start while a pass is in flight on this thread"
                )
            node = self._graph.node(node_id)
            if not isinstance(node, ExporterNode):
                raise ValidationError(
                    f"node {node_id} ({type(node).__name__}) is not an Exporter"
                )
            producers = self._graph.producers(node_id)
            src = producers[0].src if producers else None
            self._one_shots.append(node_id)
            if src is not None:
                self._one_shots.append(src)
            self._pending = True
            self._manual_export = node_id
            try:
                result = self._drain()
            finally:
                self._manual_export = None
            payload: object | None = None
            if src is not None:
                if result is None or src not in result.root_payloads:
                    raise EvaluationError(
                        "export aborted: the exporter's input could not be evaluated",
                        node_id=node_id,
                    )
                payload = result.root_payloads[src]
            return node, payload

        try:
            node, payload = _pull_and_export()
        except PvaError as exc:
            self._notify_log(
                LogRecord("error", node_id, self._title_for(node_id), f"export: {exc}")
            )
            return None
        return self._export(node, payload, viewport)

    def _export(
        self, node: ExporterNode, payload: object, viewport: object | None = None
    ) -> str | None:
        """Write ``payload`` through ``node`` with the upstream-file
        protection, report the outcome as a log record and, on success,
        fire :attr:`on_export_completed`; returns the message, or
        ``None`` after an error record."""
        node_id = node.id
        protected = self._graph.files_read_upstream(node_id)
        try:
            result = node.perform_export(payload, viewport, protected=protected)
        except (PvaError, OSError) as exc:
            self._notify_log(
                LogRecord("error", node_id, self._title_for(node_id), f"export: {exc}")
            )
            return None
        self._notify_log(
            LogRecord(
                "info", node_id, self._title_for(node_id), f"export: {result.message}"
            )
        )
        if result.paths and self.on_export_completed is not None:
            self.on_export_completed(node_id, tuple(str(p) for p in result.paths))
        return result.message

    def _write_auto_exports(self, result: PassResult | None) -> None:
        """Write each auto Exporter that was dirty when the pass began.

        An exporter writes after every pass that began with it dirty:
        an upstream change, an edit to its own rows, a session load
        (nodes start dirty); a pass with nothing changed writes
        nothing.  An exporter a manual press is handling is skipped
        (the press writes it), and one the pass skipped or failed
        writes nothing.  The input's payload comes from the pass's root
        payloads; when it is missing an error record is logged instead.
        Runs on the worker thread right after the pass."""
        if result is None:
            return
        for nid in self._auto_export_due:
            if nid == self._manual_export or nid not in result.evaluated:
                continue
            if nid not in self._graph:
                continue
            node = self._graph.node(nid)
            if not isinstance(node, ExporterNode) or not node.auto:
                continue
            producers = self._graph.producers(nid)
            if not producers:
                continue
            src = producers[0].src
            if src not in result.root_payloads:
                self._notify_log(
                    LogRecord(
                        "error",
                        nid,
                        self._title_for(nid),
                        "export: auto export aborted: the exporter's input "
                        "could not be evaluated",
                    )
                )
                continue
            self._export(node, result.root_payloads[src])

    # -- hook helpers --------------------------------------------------------

    def _title_for(self, node_id: int | None) -> str:
        """``node_id``'s current title, or ``'application'`` when the
        node is no longer (or never was) in the graph."""
        if node_id is not None and node_id in self._graph:
            return self._graph.node(node_id).title
        return "application"

    def _notify_state(self, node_id: int, action: str) -> None:
        if self.on_node_state is not None:
            self.on_node_state(node_id, action)

    def _notify_log(self, record: LogRecord) -> None:
        if self.on_log is not None:
            self.on_log(record)


class EvaluationWorker(QObject):
    """The thin QObject hosting one scheduler on a worker QThread.

    Every decision lives in the :class:`EvaluationScheduler`; this
    wrapper only exposes queued-slot entry points (they execute on the
    worker thread once :meth:`start` has moved the object there) and
    republishes the scheduler's plain hooks as Qt signals, which cross
    back to the GUI thread as queued connections.

    Parameters
    ----------
    scheduler : EvaluationScheduler
        The scheduling logic to host.  A scheduler admits at most one
        worker: constructing a second
        ``EvaluationWorker`` over the same scheduler would double-chain
        its hooks, so the constructor asserts single ownership.
    viewport : object, optional
        Handed to export presses (screenshot/movie kinds -- deferred: needs
        the viewport).

    Notes
    -----
    Threading protocol: the GUI thread invokes the slots via queued
    connections (``requestPass`` etc. run on the worker thread) and may
    additionally call :meth:`supersede` *directly* — it only sets the
    scheduler's cancel flag (and fires declared hard interrupts), which
    is exactly the cross-thread signal the mid-pass poll reads.
    """

    #: One pass applied: carries (PassResult, roots tuple).  The roots
    #: ride along so GUI-side serialization points (a pass-completion
    #: consumer's every-root commit check) can be driven across the
    #: thread boundary.
    passCompleted = Signal(object, object)
    #: A node's displayed state should change: (node_id, action), where
    #: action is 'pending' | 'started' | 'clear' | 'refresh' (plain data, no
    #: model touched on this thread).
    nodeStateChanged = Signal(int, str)
    #: One demand root's payload is ready to commit on the GUI thread.
    commitReady = Signal(int, object)
    #: One terminal log record (appended to TerminalModel by
    #: PassDispatch, on the GUI thread).
    logReady = Signal(object)
    #: One pass's metrics ingestion: (PassResult, Graph, cache_hit_ids).
    metricsReady = Signal(object, object, object)
    #: One export wrote files: (exporter_id, tuple of written paths).
    exportCompleted = Signal(int, object)

    def __init__(
        self,
        scheduler: EvaluationScheduler,
        viewport: object | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        assert not getattr(scheduler, "_worker_attached", False), (
            "EvaluationScheduler already has an EvaluationWorker attached "
            "-- construct at most one worker per scheduler (hook chaining "
            "is not idempotent)"
        )
        scheduler._worker_attached = True
        self._scheduler = scheduler
        self.viewport = viewport
        self._thread: QThread | None = None
        scheduler.commit = chain_callbacks(scheduler.commit, self._emit_commit)
        scheduler.on_pass_completed = chain_callbacks(
            scheduler.on_pass_completed, self._emit_pass
        )
        scheduler.on_node_state = chain_callbacks(
            scheduler.on_node_state, self._emit_state
        )
        scheduler.on_log = chain_callbacks(scheduler.on_log, self._emit_log)
        scheduler.on_metrics = chain_callbacks(scheduler.on_metrics, self._emit_metrics)
        scheduler.on_export_completed = chain_callbacks(
            scheduler.on_export_completed, self._emit_export
        )

    @property
    def scheduler(self) -> EvaluationScheduler:
        """The hosted scheduling logic."""
        return self._scheduler

    @property
    def started(self) -> bool:
        """True once :meth:`start` has moved this worker to its thread.

        Before this, Qt auto connections to this object's slots resolve
        direct (same thread, synchronous) -- the headless-test mode the
        module docstring describes.  :class:`~_pva.controllers.
        dispatch.PassDispatch` uses this to decide whether its frame
        latch (a ``QTimer``, which needs a running event loop to ever
        fire) is safe to arm.
        """
        return self._thread is not None

    # -- worker-thread entry points (invoke via queued connections) --------

    @Slot(object)
    def requestPass(self, generation: int | None = None) -> None:
        """Run (or queue) an evaluation pass on the worker thread."""
        self._scheduler.request_pass(generation=generation)

    @Slot(int)
    def evaluateNow(self, node_id: int) -> None:
        """One-shot demand root for ``node_id`` (evaluate-now press)."""
        self._scheduler.evaluate_now(node_id)

    @Slot(object)
    def evaluateMany(self, ids: tuple[int, ...]) -> None:
        """One-shot demand roots for every id in ``ids``, one pass."""
        self._scheduler.evaluate_many(ids)

    @Slot(int)
    def runExport(self, node_id: int) -> None:
        """Run an export press on the worker (pull + write)."""
        self._scheduler.run_export(node_id, self.viewport)

    @Slot(object, object)
    def rebind(self, graph: Graph, graph_model: object) -> None:
        """Rebind the hosted scheduler to a fresh graph (session load),
        on the worker thread -- closes the race where a pass
        already queued on the old graph would otherwise start after the
        GUI thread has already swapped its models.  ``graph_model``
        rides along on the triggering signal for symmetry with
        :class:`~_pva.controllers.dispatch.PassDispatch`'s own
        rebind (which uses it, separately, on the GUI thread, to repoint
        its model references) -- the scheduler itself holds no model
        reference."""
        self._scheduler.rebind(graph)

    # -- direct-call (any thread) ------------------------------------------

    def supersede(self) -> None:
        """Cancel the executing pass at the next node boundary (and
        hard-interrupt declared engines).  Safe from any thread: it only
        sets flags the worker polls."""
        self._scheduler.mark_supersede()

    # -- thread lifecycle --------------------------------------------------

    def start(self) -> QThread:
        """Create the worker QThread, move onto it, and start it."""
        if self._thread is None:
            self._thread = QThread()
            self.moveToThread(self._thread)
            self._thread.start()
        return self._thread

    def stop(self, timeout_ms: int | None = None) -> None:
        """Quit and join the worker thread (if started).

        Parameters
        ----------
        timeout_ms : int, optional
            Bounded wait: a window close must never
            hang indefinitely behind a long-running node.  ``None``
            (default) waits unbounded, as before; a caller closing the
            window passes a bound and forces the interrupt itself
            beforehand (``PvaCore.shutdown``) -- when the thread does
            not finish in time it is simply abandoned (dropped from
            this object; the OS reclaims it once the process exits).
        """
        if self._thread is not None:
            thread = self._thread
            thread.quit()
            if timeout_ms is None:
                thread.wait()
            else:
                thread.wait(timeout_ms)
            self._thread = None

    # -- hook → signal republication ---------------------------------------

    def _emit_commit(self, root_id: int, payload: object) -> None:
        self.commitReady.emit(root_id, payload)

    def _emit_pass(self, result: PassResult, roots: tuple[int, ...]) -> None:
        self.passCompleted.emit(result, roots)

    def _emit_state(self, node_id: int, action: str) -> None:
        self.nodeStateChanged.emit(node_id, action)

    def _emit_log(self, record: LogRecord) -> None:
        self.logReady.emit(record)

    def _emit_export(self, node_id: int, paths: tuple[str, ...]) -> None:
        self.exportCompleted.emit(node_id, paths)

    def _emit_metrics(
        self, result: PassResult, graph: Graph, cache_hit_ids: frozenset[int]
    ) -> None:
        self.metricsReady.emit(result, graph, cache_hit_ids)
