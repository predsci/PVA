"""MetricsModel: live session metrics behind the metrics pane.

The metrics pane shows node count, the selected node's id and type
(plus its cached payload's shape/dtype/unit/component metadata),
per-node and total payload memory, the last evaluation-pass duration and
per-node timings, and cache hit counts (SCHEMA, "GUI surfaces").  This
model wraps the base :class:`~_pva.base.graph.Graph` read-only —
node count and payload memory are derived from it, never mirrored — and
holds the pass/selection/cache-hit bookkeeping that has no base home.

Feeding
-------
- :meth:`ingest_pass` — the GUI-side :class:`~_pva.controllers.
  dispatch.PassDispatch` hands over each completed
  :class:`~_pva.base.graph.PassResult` together with the graph and
  the pass's cache-hit ids, in a single call: timings, memory, and
  cache-hit bookkeeping update together, emitting ``metricsChanged``
  exactly once per pass rather than the ``2 + k``
  emissions three separate feed calls would cost.
- :meth:`update_from_pass` / :meth:`update_memory` /
  :meth:`record_cache_hit` — the individual feeds :meth:`ingest_pass`
  composes; each still emits on its own and remains public for callers
  that only have one piece of the picture.
- :meth:`refresh` — re-measures memory and emits; wired to node
  dirtying and to viewport commits so the pane tracks cache clears and
  new actors between passes.
- :meth:`set_selection` — fed by ``GraphEditingController._on_selection``
  (the id when exactly one node is selected, else ``None``).

Every feed emits ``metricsChanged``; the pane re-reads
:meth:`snapshot`, a plain dict safe to render.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

from PySide6.QtCore import QObject, Signal

from ..base.graph import Graph, PassResult
from .abc import BaseModel
from .payload import payload_summary

__all__ = ["MetricsModel", "SceneEntry"]


class SceneEntry(NamedTuple):
    """One Plot's dataset as it sits in one Plotter's scene."""

    plotter_id: int
    n_points: int
    n_cells: int
    arrays: tuple[str, ...]
    nbytes: int


class MetricsModel(BaseModel):
    """Session-metrics bookkeeping over one base :class:`Graph`.

    Parameters
    ----------
    graph : Graph
        The wrapped base graph (read-only here).
    parent : QObject, optional
        The usual Qt ownership parent.
    """

    metricsChanged = Signal()

    def __init__(self, graph: Graph, parent: QObject | None = None) -> None:
        super().__init__(graph, parent)
        self._selection: int | None = None
        self._last_pass_duration: float | None = None
        self._timings: dict[int, float] = {}
        self._failed_count: int = 0
        self._skipped_count: int = 0
        self._memory_per_node: dict[int, int] = {}
        self._memory_total: int = 0
        self._cache_hits: dict[int, int] = {}
        self._last_summaries: dict[int, Any] = {}
        self._last_files: dict[int, tuple] = {}
        #: ``probe(node_id)`` -> the node's per-Plotter scene entries;
        #: injected by the app layer (models cannot import views).
        self.scene_probe: Callable[[int], tuple[SceneEntry, ...]] | None = None
        #: ``probe()`` -> bytes held by every actor in every viewport.
        self.scene_bytes_probe: Callable[[], int] | None = None

    # -- feeds ---------------------------------------------------------------

    def ingest_pass(
        self,
        result: PassResult,
        graph: Graph,
        cache_hit_ids: Iterable[int] = (),
    ) -> None:
        """Ingest one completed pass: timings, memory, and cache hits
        together, emitting ``metricsChanged`` exactly once.

        Parameters
        ----------
        result : PassResult
            The applied pass.
        graph : Graph
            The graph to measure payload memory over (the pass's own
            graph -- passed explicitly since this model no longer
            assumes it is called against its wrapped :attr:`base`).
        cache_hit_ids : iterable of int, optional
            Root ids the pass resolved from cache without evaluating
            (clean cache-hit roots).
        """
        self._ingest_timings(result)
        self._ingest_memory(graph)
        self._last_summaries.update(result.summaries)
        self._last_files.update(result.files)
        self._prune_summaries(graph)
        for node_id in cache_hit_ids:
            self._ingest_cache_hit(node_id)
        self._emit("metricsChanged")

    def update_from_pass(self, result: PassResult) -> None:
        """Ingest one completed evaluation pass.

        Stores the pass duration (the sum of its per-node timings), the
        per-node timings themselves, and the failed/skipped counts; then
        emits ``metricsChanged``.
        """
        self._ingest_timings(result)
        self._emit("metricsChanged")

    def update_memory(self, graph: Graph | None = None) -> None:
        """Recompute payload memory over cached payloads.

        Sums ``payload.nbytes`` for every node holding a cache whose
        payload exposes an integer ``nbytes`` (all base payload types
        do); non-payload cached results (a Plot's RenderSpec, a cached
        ``None``) are guarded and contribute nothing.

        Parameters
        ----------
        graph : Graph, optional
            The graph to measure; defaults to the wrapped base graph.
        """
        self._ingest_memory(self.base if graph is None else graph)
        self._emit("metricsChanged")

    def refresh(self, *_args: object) -> None:
        """Re-measure payload memory and emit ``metricsChanged`` -- the
        hook for events that change what the pane shows without a pass
        (a node dirtied, a cache cleared, an actor committed)."""
        self._ingest_memory(self.base)
        self._prune_summaries(self.base)
        self._emit("metricsChanged")

    def record_cache_hit(self, node_id: int) -> None:
        """Count one clean-cached short-circuit for ``node_id`` (fed by
        the pass-application layer) and emit ``metricsChanged``."""
        self._ingest_cache_hit(node_id)
        self._emit("metricsChanged")

    def set_selection(self, node_id: int | None) -> None:
        """Track the selected node and emit ``metricsChanged``.  Fed the
        id only when exactly one node is selected; ``None`` for zero or
        many (``GraphEditingController._on_selection``)."""
        self._selection = None if node_id is None else int(node_id)
        self._emit("metricsChanged")

    # -- feed internals (no emission -- composed by ingest_pass) -------------

    def _ingest_timings(self, result: PassResult) -> None:
        self._timings = dict(result.timings)
        self._last_pass_duration = float(sum(result.timings.values()))
        self._failed_count = len(result.failed)
        self._skipped_count = len(result.skipped)

    def _ingest_memory(self, graph: Graph) -> None:
        per_node: dict[int, int] = {}
        for node in graph.nodes():
            if not node.has_cache:
                continue
            nbytes = getattr(node.cached_payload, "nbytes", None)
            if isinstance(nbytes, int) and not isinstance(nbytes, bool):
                per_node[node.id] = nbytes
        self._memory_per_node = per_node
        self._memory_total = sum(per_node.values())

    def _prune_summaries(self, graph: Graph) -> None:
        for node_id in [n for n in self._last_summaries if n not in graph]:
            del self._last_summaries[node_id]
        for node_id in [n for n in self._last_files if n not in graph]:
            del self._last_files[node_id]

    def _ingest_cache_hit(self, node_id: int) -> None:
        self._cache_hits[node_id] = self._cache_hits.get(node_id, 0) + 1

    # -- readout -------------------------------------------------------------

    @property
    def cache_hits(self) -> dict[int, int]:
        """A copy of the per-node cache-hit counters."""
        return dict(self._cache_hits)

    def snapshot(self) -> dict[str, Any]:
        """The pane's readout as one plain dict.

        Returns
        -------
        dict
            Keys: ``node_count`` (int), ``selected_id`` (int or None),
            ``selected_type`` (type name str, or None when nothing valid
            is selected), ``selected_payload`` (a
            :class:`~_pva.models.payload.PayloadSummary`, the
            string sentinel ``"dirty"``, or ``None`` -- **present only**
            for a single valid selection; absent for no/multi
            selection), ``selected_files`` (the selected node's files in
            use from its last evaluation, a tuple of ``(label,
            absolute path)`` pairs, empty when none -- present with
            ``selected_payload``), ``memory_total`` (int bytes),
            ``memory_per_node`` (dict id -> bytes),
            ``last_pass_duration`` (float seconds, or None before any
            pass), ``timings`` (dict id -> seconds), ``failed`` /
            ``skipped`` (ints, last pass), ``cache_hits``
            (dict id -> count).  A selected node also carries
            ``selected_payload_source`` (``"cached"``, ``"last pass"``
            when only the last pass's summary survives, else ``None``),
            and -- with the probes injected -- ``scene_memory`` (int
            bytes) and ``scene_entries`` (the selected node's
            :class:`SceneEntry` tuple).
        """
        selected_id = self._selection
        selected_type: str | None = None
        has_selection = selected_id is not None and selected_id in self.base
        selected_payload: object = None
        source: str | None = None
        if has_selection:
            node = self.base.node(selected_id)
            selected_type = type(node).type_name
            if node.has_cache:
                selected_payload = payload_summary(node.cached_payload)
                source = "cached"
            elif selected_id in self._last_summaries:
                selected_payload = self._last_summaries[selected_id]
                source = "last pass"
            else:
                selected_payload = "dirty"
        else:
            selected_id = None  # a removed selection reads as none
        snapshot: dict[str, Any] = {
            "node_count": len(self.base),
            "selected_id": selected_id,
            "selected_type": selected_type,
            "memory_total": self._memory_total,
            "memory_per_node": dict(self._memory_per_node),
            "last_pass_duration": self._last_pass_duration,
            "timings": dict(self._timings),
            "failed": self._failed_count,
            "skipped": self._skipped_count,
            "cache_hits": dict(self._cache_hits),
        }
        if has_selection:
            snapshot["selected_payload"] = selected_payload
            snapshot["selected_payload_source"] = source
            snapshot["selected_files"] = self._last_files.get(selected_id, ())
        if self.scene_bytes_probe is not None:
            snapshot["scene_memory"] = self._probe_scene_bytes()
        if has_selection and self.scene_probe is not None:
            snapshot["scene_entries"] = self._probe_scene(selected_id)
        return snapshot

    def _probe_scene_bytes(self) -> int:
        try:
            return int(self.scene_bytes_probe())
        except Exception:  # noqa: BLE001 -- a viewport fault must not break the pane
            return 0

    def _probe_scene(self, node_id: int) -> tuple[SceneEntry, ...]:
        try:
            return tuple(self.scene_probe(node_id))
        except Exception:  # noqa: BLE001 -- a viewport fault must not break the pane
            return ()
