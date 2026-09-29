"""PassDispatch: the GUI-side trigger hub over one :class:`EvaluationWorker`.

Threading (SCHEMA "Execution model" — the GUI thread never evaluates)
---------------------------------------------------------------------
Every evaluation trigger flows through :class:`PassDispatch`, a
GUI-thread ``QObject`` whose trigger *signals* connect to the
:class:`~_pva.controllers.worker.EvaluationWorker` slots.  Qt auto
connections resolve by the worker's thread affinity, so one wiring
serves both modes: before ``worker.start()`` (headless tests) the
slots run synchronously in the caller's thread; once the window shows
and the worker thread starts, every trigger is queued to the worker.
Scrub and edit triggers additionally call ``worker.supersede()``
**directly** (flag-only, thread-safe) before the queued request — an
executing pass cancels at its next node boundary.  Worker results
return through the worker's signals into ``PassDispatch`` (a
GUI-thread receiver → queued delivery) and fan out to plain hooks:
commits, node states, and pass completions.

Model application lives here
----------------------------
:class:`~_pva.controllers.worker.EvaluationScheduler` never touches
a model — it reports plain data (node-state actions, log records,
metrics ingestion tuples, the ``PassResult`` itself) through the
worker's queued signals.  This class is where that data becomes a
model mutation, and it therefore runs **only** on the GUI thread: the
whole point of the queued-signal boundary is that this code executes
after the worker's data crossed threads, never before.  Canvas
evaluation-feedback / nested-payload-box orchestration is a separate
concern, factored out into :class:`~_pva.controllers.feedback.
FeedbackRelay` -- this class is trigger hub and model application
only.

Coalescing
----------
A dirty walk fires ``GraphModel.nodeDirtied`` once per walked node, and
every GUI-side handler that reacts to it (the render-only Plot path,
the auto-evaluate path) calls :meth:`request_pass`.  Once the worker
thread has started, each such call would otherwise queue its own
``requestPass`` slot invocation -- N separate, fully-serialized passes
for one edit (previously, one parameter edit produced 4 requests and
4 full passes).  The fix is a per-tick
frame latch: the first :meth:`request_pass` call of a batch supersedes
(once) and arms a ``QTimer.singleShot(0, ...)``; every call before it
fires is a no-op (no further supersede, no further arm); the timer's
callback is what actually emits the trigger signal, so an entire
synchronous burst of calls (a whole dirty walk) collapses to exactly
one supersede and one queued pass request.  The latch is armed only
once the worker has started (:attr:`~_pva.controllers.worker.
EvaluationWorker.started`) -- before that (headless tests, no running
event loop to ever fire the timer) every call supersedes and emits
directly, exactly as before, preserving synchronous headless dispatch.
Each emitted request is additionally stamped with a monotonically
increasing generation counter the scheduler uses as a defense-in-depth
check (see :mod:`~_pva.controllers.worker`'s module docstring for what
it actually catches).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from PySide6.QtCore import QObject, QTimer, Signal

from ..base.graph import Graph, PassResult
from ..base.settings import get_settings
from ..models.graph import GraphModel
from ..models.metrics import MetricsModel
from ..models.terminal import LogRecord, TerminalModel
from .worker import EvaluationWorker

__all__ = ["PassDispatch"]


class PassDispatch(QObject):
    """GUI-side trigger hub over one :class:`EvaluationWorker`.

    Duck-types the scheduler surface the GUI-side controllers use
    (``request_pass`` / ``evaluate_now`` / ``on_pass_completed``), so a
    pass-completion consumer can chain a serialization point here and
    run entirely on the GUI thread while passes run on the worker.

    Trigger signals connect to the worker's queued slots (auto
    connections: synchronous until the worker thread starts, queued
    after); worker result signals connect back to this GUI-thread
    object (queued after start) and fan out to the plain hooks below,
    after this class has already applied each signal's plain data to
    the injected models.

    Parameters
    ----------
    worker : EvaluationWorker
        The scheduler-hosting worker to trigger and listen to.
    graph_model : GraphModel, optional
        For ``NodeModel`` runtime-state application.
    terminal_model : TerminalModel, optional
        Failure / export log records are appended here.
    metrics_model : MetricsModel, optional
        Fed ``ingest_pass`` once per applied pass.
    timer_factory : callable, optional
        ``() -> QTimer``-shaped object -- the seam tests inject a
        recording double through; defaults to a real ``QTimer``
        factory.  Backs the slow-evaluation-pass warning timer
        (below).
    parent : QObject, optional
        The usual Qt ownership parent.

    Attributes
    ----------
    on_pass_completed : callable or None
        ``(PassResult, roots)`` after each applied pass (GUI thread).
    on_commit : callable or None
        ``(root_id, payload)`` per committed demand root (GUI thread).
    on_node_state : callable or None
        ``(node_id, action)`` per displayed-state change (GUI thread);
        ``action`` is the same ``'pending'`` / ``'clear'`` /
        ``'refresh'`` vocabulary the worker reports -- the exact
        value applied, not a re-read of the model afterward.

    Notes
    -----
    Every dirty node in a pass's demanded closure is marked
    ``'pending'`` up front and cleared only as the pass's result is
    applied (:mod:`~_pva.controllers.worker`'s module docstring, "Node
    runtime states") -- so a slow *evaluation*, not a slow node, is
    what a user waiting on a long field-line trace needs to hear
    about.  This class therefore times the pass, not each node: the
    first ``'pending'`` of a pass (no timer running yet) arms one
    single-shot timer, read live from ``evaluation.slow_warning`` (0
    disables); every further ``'pending'`` before it fires adds to the
    same pass's still-pending node id set, and every ``'clear'`` /
    ``'refresh'`` drops from that set (emptying it cancels the timer
    early). If the timer fires, one warning naming the still-pending
    nodes is appended to the terminal log -- before the tracer's own
    ``tracer.timeout`` fires, when one of them is a trace node. The
    timer and the pending set are also dropped the moment the pass
    completes (``_relay_pass``), whether or not the warning ever
    fired.
    """

    _passRequested = Signal(object)  # generation: int | None
    _evaluateNow = Signal(int)
    _evaluateMany = Signal(object)  # tuple[int, ...]
    _runExport = Signal(int)
    _rebindGraph = Signal(object, object)  # (Graph, GraphModel | None)

    def __init__(
        self,
        worker: EvaluationWorker,
        graph_model: GraphModel | None = None,
        terminal_model: TerminalModel | None = None,
        metrics_model: MetricsModel | None = None,
        timer_factory: Callable[[], QTimer] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._worker = worker
        self.graph_model = graph_model
        self.terminal_model = terminal_model
        self.metrics_model = metrics_model
        self._timer_factory = timer_factory if timer_factory is not None else QTimer
        self._slow_timer: QTimer | None = None
        self._slow_pending: set[int] = set()
        self.on_pass_completed: Callable[[PassResult, tuple[int, ...]], None] | None = (
            None
        )
        self.on_commit: Callable[[int, object], None] | None = None
        self.on_node_state: Callable[[int, str], None] | None = None
        self._generation = 0
        self._latch_armed = False
        self._passRequested.connect(worker.requestPass)
        self._evaluateNow.connect(worker.evaluateNow)
        self._evaluateMany.connect(worker.evaluateMany)
        self._runExport.connect(worker.runExport)
        self._rebindGraph.connect(worker.rebind)
        worker.passCompleted.connect(self._relay_pass)
        worker.commitReady.connect(self._relay_commit)
        worker.nodeStateChanged.connect(self._relay_state)
        worker.logReady.connect(self._relay_log)
        worker.metricsReady.connect(self._relay_metrics)

    # -- triggers (any GUI-side caller) -------------------------------------

    def request_pass(self) -> None:
        """Supersede-then-request: cancel an executing pass at its next
        node boundary (direct, flag-only) and queue a fresh pass.

        Coalesced by the per-tick frame latch (module docstring)
        once the worker thread has started: ``supersede`` itself runs
        only once per latched tick (the first call of a dirty walk's
        burst arms the latch and supersedes; every further call before
        the tick fires is a pure no-op), so one dirty walk interrupts
        an executing pass exactly once.  Before the worker has started,
        every call supersedes and emits directly (headless synchronous
        dispatch, unchanged).
        """
        if self._worker.started:
            if not self._latch_armed:
                self._worker.supersede()
                self._arm_latch()
        else:
            self._worker.supersede()
            self._generation += 1
            self._passRequested.emit(self._generation)

    def _arm_latch(self) -> None:
        self._latch_armed = True
        QTimer.singleShot(0, self._fire_latch)

    def _fire_latch(self) -> None:
        self._latch_armed = False
        self._generation += 1
        self._passRequested.emit(self._generation)

    def evaluate_now(self, node_id: int) -> None:
        """One-shot demand root for ``node_id`` (evaluate-now press,
        render-only redraw), with the same supersede protocol."""
        self._worker.supersede()
        self._evaluateNow.emit(int(node_id))

    def evaluate_many(self, ids: Iterable[int]) -> None:
        """One-shot demand roots for every id in ``ids``, one pass
        (the Evaluate action over a selection)."""
        self._worker.supersede()
        self._evaluateMany.emit(tuple(int(i) for i in ids))

    def run_export(self, node_id: int) -> None:
        """Queue an export press (queues behind a running pass)."""
        self._runExport.emit(int(node_id))

    def supersede(self) -> None:
        """Flag-only cancel of the executing pass (safe any thread)."""
        self._worker.supersede()

    def rebind(
        self,
        graph: Graph,
        graph_model: GraphModel | None,
        metrics_model: MetricsModel | None = None,
        terminal_model: TerminalModel | None = None,
    ) -> None:
        """Rebind to a freshly loaded graph (session load).

        Updates this dispatch's own model references synchronously (GUI
        thread -- no race, this object always lives there), then queues
        the scheduler's own rebind onto the worker thread so a pass
        already queued on the old graph cannot start after the swap.
        """
        self.graph_model = graph_model
        if metrics_model is not None:
            self.metrics_model = metrics_model
        if terminal_model is not None:
            self.terminal_model = terminal_model
        self._rebindGraph.emit(graph, graph_model)

    # -- worker-signal relays (GUI thread) -- model application ------------

    def _relay_pass(self, result: PassResult, roots: tuple[int, ...]) -> None:
        self._slow_pending.clear()
        self._cancel_slow_timer()
        if self.on_pass_completed is not None:
            self.on_pass_completed(result, tuple(roots))

    def _relay_commit(self, root_id: int, payload: object) -> None:
        if self.on_commit is not None:
            self.on_commit(root_id, payload)

    def _relay_state(self, node_id: int, action: str) -> None:
        if self.graph_model is not None:
            try:
                model = self.graph_model.node_model(node_id)
            except KeyError:
                model = None
            if model is not None:
                if action == "pending":
                    model.set_runtime_state("pending")
                elif action == "clear":
                    model.clear_runtime_state()
                elif action == "refresh":
                    model.refresh_state()
        if action == "pending":
            self._slow_pending.add(node_id)
            self._arm_slow_timer()
        else:
            self._slow_pending.discard(node_id)
            if not self._slow_pending:
                self._cancel_slow_timer()
        if self.on_node_state is not None:
            self.on_node_state(node_id, action)

    def _arm_slow_timer(self) -> None:
        """Start the pass's slow-evaluation timer, unless one is
        already running or ``evaluation.slow_warning`` disables it."""
        if self._slow_timer is not None:
            return
        settings = get_settings()
        threshold = settings.get("evaluation.slow_warning")
        if threshold <= 0:
            return
        tracer_timeout = settings.get("tracer.timeout")
        timer = self._timer_factory()
        timer.setParent(self)
        timer.setSingleShot(True)
        timer.timeout.connect(lambda: self._warn_slow_pass(threshold, tracer_timeout))
        self._slow_timer = timer
        timer.start(round(threshold * 1000))

    def _cancel_slow_timer(self) -> None:
        """Stop and drop the pass's slow-evaluation timer, if any."""
        timer = self._slow_timer
        self._slow_timer = None
        if timer is not None:
            timer.stop()

    def _warn_slow_pass(self, threshold: float, tracer_timeout: float) -> None:
        """The pass timer's fired slot: log one warning naming the
        nodes still pending, mentioning ``tracer.timeout`` when one of
        them is a Tracer / trace node."""
        self._slow_timer = None
        pending_ids = sorted(self._slow_pending)
        titles: list[str] = []
        has_trace = False
        if self.graph_model is not None:
            for node_id in pending_ids:
                try:
                    model = self.graph_model.node_model(node_id)
                except KeyError:
                    continue
                titles.append(model.title)
                if "Trace" in type(model.base).__name__:
                    has_trace = True
        shown = ", ".join(titles[:4])
        if len(titles) > 4:
            shown += "…"
        message = (
            f"evaluation has been running for {threshold:.0f} s "
            f"({len(pending_ids)} node(s) still pending: {shown})"
        )
        if has_trace:
            message += f" -- the tracer times out after {tracer_timeout:.0f} s"
        self._relay_log(LogRecord("info", None, "evaluate", message))

    def _relay_log(self, record: LogRecord) -> None:
        if self.terminal_model is not None:
            self.terminal_model.append(record)

    def _relay_metrics(
        self, result: PassResult, graph: Graph, cache_hit_ids: frozenset[int]
    ) -> None:
        if self.metrics_model is not None:
            self.metrics_model.ingest_pass(result, graph, cache_hit_ids)
