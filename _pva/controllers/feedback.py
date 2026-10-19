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

Each node's glow begins on the worker's per-node ``started``
notification (the previous node hands off to its fade); once the pass
result arrives, failed nodes get the persistent error border, the node
still running completes (fades out), and every evaluated node's payload
description refreshes its card's nested payload box.
"""

from __future__ import annotations

from typing import Any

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
    """

    def __init__(self, scene: Any = None, feedback: Any = None) -> None:
        self.scene = scene
        self.feedback = feedback

    def node_dirtied(self, node_id: int) -> None:
        self.feedback.node_dirtied(node_id)

    def node_state(self, node_id: int, action: str) -> None:
        """Reads ``action`` directly -- no re-read of the node's
        runtime state, which a fast pass may already have moved past by
        the time this queued notification runs."""
        if action == "started":
            self.feedback.begin_node(node_id)

    def pass_completed(self, result: PassResult, roots: tuple[int, ...]) -> None:
        for nid in result.failed:
            self.feedback.fail_node(nid)
        active = self.feedback.state.active
        if active is not None:
            self.feedback.complete_node(active)
        self._refresh_payload_boxes(result)

    def _refresh_payload_boxes(self, result: PassResult) -> None:
        graph: Graph = self.scene.graph_model.base
        for nid, summary in pass_payload_feed(result, graph).items():
            if nid in graph:
                self.scene.set_node_payload(nid, summary)
