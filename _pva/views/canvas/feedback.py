"""The evaluation-feedback animation.

SCHEMA ("GUI surfaces", Evaluation feedback): the evaluation pass is
visualized as charge moving through a circuit.  While a node evaluates,
**all** of its incoming edges animate with a yellow hue traveling along
the path; on completion its border flashes; on failure the animation
stops and the node's border turns red, persisting with the error badge
until the node is retried or re-dirtied.

Purely observational: this module never touches scheduling.  It is
driven by the evaluation worker's signals through **queued connections**
into the GUI-thread slots :meth:`EvaluationFeedback.begin_node` /
:meth:`~EvaluationFeedback.complete_node` /
:meth:`~EvaluationFeedback.fail_node`; ``GraphModel.nodeDirtied``
should additionally be wired to :meth:`~EvaluationFeedback.node_dirtied`
so error borders clear on re-dirty.

The state transitions live in the plain-python
:class:`FeedbackStateMachine` (headless-testable, no timers); the
:class:`EvaluationFeedback` QObject drives it with two QTimers -- the
repeating dash-offset tick and the one-shot flash restore.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import shiboken6
from PySide6.QtCore import QObject, QTimer, Slot

from ..style import FEEDBACK

if TYPE_CHECKING:
    from .edge_item import EdgeItem
    from .scene import GraphScene

__all__ = ["FeedbackStateMachine", "EvaluationFeedback"]


class FeedbackStateMachine:
    """The pure feedback state: active node, dash offset, error set.

    Single-flight execution means at most one node evaluates at a time,
    so one ``active`` slot suffices; error membership persists per node
    until a retry (``begin``) or a re-dirty (``dirtied``).
    """

    def __init__(self) -> None:
        self.active: int | None = None
        self.offset: float = 0.0
        self._errors: set[int] = set()

    def begin(self, node_id: int) -> None:
        """Start animating ``node_id`` (clears its persistent error)."""
        self.active = node_id
        self.offset = 0.0
        self._errors.discard(node_id)

    def complete(self, node_id: int) -> bool:
        """End ``node_id``'s animation; True iff it was the active node
        (the caller then flashes its border)."""
        if self.active != node_id:
            return False
        self.active = None
        return True

    def fail(self, node_id: int) -> None:
        """Stop the animation and mark ``node_id`` persistently errored."""
        if self.active == node_id:
            self.active = None
        self._errors.add(node_id)

    def dirtied(self, node_id: int) -> bool:
        """A re-dirty clears the persistent error; True iff it was set."""
        if node_id in self._errors:
            self._errors.discard(node_id)
            return True
        return False

    def is_error(self, node_id: int) -> bool:
        """True while ``node_id`` carries the persistent error border."""
        return node_id in self._errors

    def tick(self, step: float) -> float | None:
        """Advance the dash offset by ``step`` while a node is active.

        Returns the new offset, or ``None`` when idle.
        """
        if self.active is None:
            return None
        self.offset += step
        return self.offset


class EvaluationFeedback(QObject):
    """GUI-thread animator over one :class:`GraphScene`.

    Parameters
    ----------
    scene : GraphScene
        The canvas whose edge/node items are styled.  Read through its
        public lookups (``incoming_edge_items`` / ``node_item``);
        nothing is mutated beyond item styling.
    parent : QObject, optional
        The usual Qt ownership parent.
    """

    def __init__(self, scene: GraphScene, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._scene = scene
        self.state = FeedbackStateMachine()
        self._edges: list[EdgeItem] = []
        self._timer = QTimer(self)
        self._timer.setInterval(int(FEEDBACK["tick_ms"]))  # type: ignore[arg-type]
        self._timer.timeout.connect(self._on_tick)

    # -- worker-driven slots (queued connections) ---------------------------

    @Slot(int)
    def begin_node(self, node_id: int) -> None:
        """The worker started evaluating ``node_id``: start the
        traveling dash (the feedback hue, ``FEEDBACK['hue']``) on all
        of its incoming edges."""
        self._stop_edges()
        self.state.begin(node_id)
        item = self._scene.node_item(node_id)
        if item is not None:
            item.set_error_outline(False)
        self._edges = self._scene.incoming_edge_items(node_id)
        for edge in self._edges:
            edge.set_feedback(0.0)
        if self._edges:
            self._timer.start()

    @Slot(int)
    def complete_node(self, node_id: int) -> None:
        """The node completed: stop the dash and flash its border."""
        if not self.state.complete(node_id):
            return
        self._stop_edges()
        item = self._scene.node_item(node_id)
        if item is not None:
            item.set_flash(True)

            def _restore() -> None:
                # The scene may have been rebuilt (session load) before
                # the timer fires; the C++ side of the item is then gone.
                if shiboken6.isValid(item):
                    item.set_flash(False)

            QTimer.singleShot(
                int(FEEDBACK["flash_ms"]),  # type: ignore[arg-type]
                _restore,
            )

    @Slot(int)
    def fail_node(self, node_id: int) -> None:
        """The node failed: stop the dash; the red border persists with
        the error badge until retry or re-dirty."""
        self.state.fail(node_id)
        self._stop_edges()
        item = self._scene.node_item(node_id)
        if item is not None:
            item.set_error_outline(True)

    @Slot(int)
    def node_dirtied(self, node_id: int) -> None:
        """A re-dirty clears the persistent error border (wire from
        ``GraphModel.nodeDirtied``)."""
        if self.state.dirtied(node_id):
            item = self._scene.node_item(node_id)
            if item is not None:
                item.set_error_outline(False)

    # -- internals -----------------------------------------------------------

    def _stop_edges(self) -> None:
        self._timer.stop()
        for edge in self._edges:
            edge.set_feedback(None)
        self._edges = []

    def _on_tick(self) -> None:
        offset = self.state.tick(float(FEEDBACK["dash_step"]))  # type: ignore[arg-type]
        if offset is None:
            self._stop_edges()
            return
        for edge in self._edges:
            edge.set_feedback(offset)
