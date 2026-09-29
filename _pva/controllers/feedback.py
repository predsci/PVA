"""FeedbackRelay: canvas evaluation-feedback + nested-payload-box
orchestration.

Factored out of ``app.py`` (line budget): the window
chains :meth:`~FeedbackRelay.node_dirtied` /
:meth:`~FeedbackRelay.node_state` / :meth:`~FeedbackRelay.
pass_completed` onto ``GraphModel.nodeDirtied`` /
``PassDispatch.on_node_state`` / ``PassDispatch.on_pass_completed``
exactly as it would its own methods.  Not a QObject -- plain callables
over injected ducks (``scene``, the graph canvas; ``feedback``, an
:class:`~_pva.views.canvas.feedback.EvaluationFeedback`; both replaced
wholesale on a session load, so the window updates them as attributes
rather than reconstructing this object).

A traveling dash starts on the **first** pending-marked node of a pass
(the scheduler has no per-node "about to evaluate" seam, so this marks
"a pass is executing", not the true current node); once the pass
result arrives, each evaluated node's border flashes in call order
(staggered, capped), failed nodes get the persistent error border, and
every evaluated node's payload description refreshes its card's nested
payload box.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from PySide6.QtCore import QTimer

from ..base.graph import Graph, PassResult
from ..models.payload import pass_payload_feed

__all__ = ["FeedbackRelay"]


class FeedbackRelay:
    """Canvas evaluation-feedback + nested-payload-box orchestration.

    Parameters
    ----------
    scene, feedback : object, optional
        The live canvas scene / feedback animator (both settable after
        construction).
    flash_cap : int, optional
        Max nodes flashed per pass replay.
    flash_stagger_ms : int, optional
        Milliseconds between staggered completion flashes.
    """

    def __init__(
        self,
        scene: Any = None,
        feedback: Any = None,
        *,
        flash_cap: int = 40,
        flash_stagger_ms: int = 90,
    ) -> None:
        self.scene = scene
        self.feedback = feedback
        self.flash_cap = int(flash_cap)
        self.flash_stagger_ms = int(flash_stagger_ms)

    def node_dirtied(self, node_id: int) -> None:
        self.feedback.node_dirtied(node_id)

    def node_state(self, node_id: int, action: str) -> None:
        """Reads ``action`` directly -- no re-read of the node's
        runtime state, which a fast pass may already have moved past by
        the time this queued notification runs."""
        if action == "pending" and self.feedback.state.active is None:
            self.feedback.begin_node(node_id)

    def pass_completed(self, result: PassResult, roots: tuple[int, ...]) -> None:
        for nid in result.failed:
            self.feedback.fail_node(nid)
        evaluated = list(result.evaluated)[: self.flash_cap]
        active = self.feedback.state.active
        if not evaluated and active is not None:
            self.feedback.complete_node(active)
        for i, nid in enumerate(evaluated):
            QTimer.singleShot(self.flash_stagger_ms * i, partial(self._flash_node, nid))
        self._refresh_payload_boxes(result)

    def _flash_node(self, node_id: int) -> None:
        if self.scene.node_item(node_id) is None:
            return
        self.feedback.begin_node(node_id)
        self.feedback.complete_node(node_id)

    def _refresh_payload_boxes(self, result: PassResult) -> None:
        graph: Graph = self.scene.graph_model.base
        for nid, summary in pass_payload_feed(result, graph).items():
            if nid in graph:
                self.scene.set_node_payload(nid, summary)
