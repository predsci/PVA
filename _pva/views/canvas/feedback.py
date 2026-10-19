"""The evaluation-feedback animation.

SCHEMA ("GUI surfaces", Evaluation feedback): the evaluation pass is
visualized as charge moving through a circuit.  The node currently
evaluating carries a pulsing whitish-yellow glow painted outside its
card, and a small glowing dot travels along each of its incoming edges
from the source toward the node, repeating.  When a node completes its
glow fades out over ``FEEDBACK["flash_ms"]``; on failure the glow stops
at once and the node's border turns red, persisting with the error
badge until the node is retried or re-dirtied.  Setting
``FEEDBACK["edge_style"] = "dash"`` restores the dashed-offset edge
look in place of the dot.

Purely observational: this module never touches scheduling.  It is
driven by the evaluation worker's signals through **queued connections**
into the GUI-thread slots :meth:`EvaluationFeedback.begin_node` /
:meth:`~EvaluationFeedback.complete_node` /
:meth:`~EvaluationFeedback.fail_node`; ``GraphModel.nodeDirtied``
should additionally be wired to :meth:`~EvaluationFeedback.node_dirtied`
so error borders clear on re-dirty.

All timing math lives in the plain-python :class:`FeedbackStateMachine`
(headless-testable, no timers, explicit elapsed milliseconds); the
:class:`EvaluationFeedback` QObject drives it with one repeating
QTimer that runs while any glow is lit or fading.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import shiboken6
from PySide6.QtCore import QElapsedTimer, QObject, QTimer, Slot

from ..style import FEEDBACK

if TYPE_CHECKING:
    from .edge_item import EdgeItem
    from .scene import GraphScene

__all__ = ["FeedbackFrame", "FeedbackStateMachine", "EvaluationFeedback"]


@dataclass(frozen=True)
class FeedbackFrame:
    """One animation frame: the active node (if any), the shared pulse
    ``glow_level`` (0..1), the dot ``progress`` (0..1) and the fading
    nodes' remaining milliseconds."""

    active: int | None
    glow_level: float
    progress: float
    fades: dict[int, float] = field(default_factory=dict)


class FeedbackStateMachine:
    """The pure feedback state: active node, pulse clock, dot progress,
    fading nodes and the error set.

    Single-flight execution means at most one node evaluates at a time,
    so one ``active`` slot suffices; the nodes that just finished (or
    were handed off to the next) sit in ``fading`` with their remaining
    fade time.  Error membership persists per node until a retry
    (``begin``) or a re-dirty (``dirtied``).
    """

    def __init__(self) -> None:
        self.active: int | None = None
        self.phase_ms: float = 0.0
        self.progress: float = 0.0
        self.fading: dict[int, float] = {}
        self._errors: set[int] = set()

    @staticmethod
    def _fade_ms() -> float:
        return float(FEEDBACK["flash_ms"])  # type: ignore[arg-type]

    def begin(self, node_id: int) -> None:
        """Start animating ``node_id`` (clears its persistent error).

        A previously active node is handed off: it moves into
        ``fading`` at full level.  The pulse clock restarts only when
        nothing was glowing."""
        previous = self.active
        if previous is not None and previous != node_id:
            self.fading[previous] = self._fade_ms()
        if previous is None and not self.fading:
            self.phase_ms = 0.0
        self.active = node_id
        self.progress = 0.0
        self.fading.pop(node_id, None)
        self._errors.discard(node_id)

    def complete(self, node_id: int) -> bool:
        """End ``node_id``'s animation; True iff it was the active node
        (it then fades out)."""
        if self.active != node_id:
            return False
        self.active = None
        self.fading[node_id] = self._fade_ms()
        return True

    def fail(self, node_id: int) -> None:
        """Drop ``node_id``'s glow at once and mark it persistently
        errored."""
        if self.active == node_id:
            self.active = None
        self.fading.pop(node_id, None)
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

    def glow_level(self) -> float:
        """The pulse level now: ``floor + (1 - floor) * (0.5 + 0.5 *
        sin(2 pi phase / period))``."""
        floor = float(FEEDBACK["glow_floor"])  # type: ignore[arg-type]
        period = max(float(FEEDBACK["glow_period_ms"]), 1.0)  # type: ignore[arg-type]
        wave = 0.5 + 0.5 * math.sin(2.0 * math.pi * self.phase_ms / period)
        return floor + (1.0 - floor) * wave

    def tick(self, dt_ms: float) -> FeedbackFrame | None:
        """Advance the pulse clock, the dot (``dot_speed`` path fraction
        per nominal ``tick_ms``, wrapping) and the fades by ``dt_ms``
        real milliseconds.

        Returns the new frame, or ``None`` when idle (nothing active
        and nothing fading)."""
        if self.active is None and not self.fading:
            return None
        dt = max(0.0, float(dt_ms))
        period = max(float(FEEDBACK["glow_period_ms"]), 1.0)  # type: ignore[arg-type]
        self.phase_ms = (self.phase_ms + dt) % period
        if self.active is not None:
            tick_ms = max(float(FEEDBACK["tick_ms"]), 1.0)  # type: ignore[arg-type]
            speed = float(FEEDBACK["dot_speed"])  # type: ignore[arg-type]
            self.progress = (self.progress + speed * dt / tick_ms) % 1.0
        expired = []
        for node_id, remaining in self.fading.items():
            remaining -= dt
            if remaining <= 0.0:
                expired.append(node_id)
            else:
                self.fading[node_id] = remaining
        for node_id in expired:
            del self.fading[node_id]
        if self.active is None and not self.fading:
            return FeedbackFrame(None, 0.0, self.progress, {})
        return FeedbackFrame(
            self.active, self.glow_level(), self.progress, dict(self.fading)
        )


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
        self._lit: set[int] = set()
        self._clock = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setInterval(int(FEEDBACK["tick_ms"]))  # type: ignore[arg-type]
        self._timer.timeout.connect(self._on_tick)

    # -- worker-driven slots (queued connections) ---------------------------

    @Slot(int)
    def begin_node(self, node_id: int) -> None:
        """The worker started evaluating ``node_id``: glow its card and
        start the traveling dot on all of its incoming edges.  The
        previously active node (if any) hands off to its fade."""
        self._clear_edges()
        self.state.begin(node_id)
        item = self._item(node_id)
        if item is not None:
            item.set_error_outline(False)
        self._edges = self._scene.incoming_edge_items(node_id)
        self._start()
        self._apply(self.state.tick(0.0))

    @Slot(int)
    def complete_node(self, node_id: int) -> None:
        """The node completed: stop the dot; its glow fades out."""
        if not self.state.complete(node_id):
            return
        self._clear_edges()
        self._apply(self.state.tick(0.0))

    @Slot(int)
    def fail_node(self, node_id: int) -> None:
        """The node failed: stop the glow and the dot at once; the red
        border persists with the error badge until retry or re-dirty."""
        self.state.fail(node_id)
        self._clear_edges()
        item = self._item(node_id)
        if item is not None:
            item.set_error_outline(True)
        self._apply(self.state.tick(0.0))

    @Slot(int)
    def node_dirtied(self, node_id: int) -> None:
        """A re-dirty clears the persistent error border (wire from
        ``GraphModel.nodeDirtied``)."""
        if self.state.dirtied(node_id):
            item = self._item(node_id)
            if item is not None:
                item.set_error_outline(False)

    # -- internals -----------------------------------------------------------

    def _item(self, node_id: int):
        """The live card item for ``node_id``; ``None`` when absent or
        its C++ side is gone (the scene was rebuilt by a session load
        while the animation was still running)."""
        item = self._scene.node_item(node_id)
        if item is None or not shiboken6.isValid(item):
            return None
        return item

    def _start(self) -> None:
        if not self._timer.isActive():
            self._clock.start()
            self._timer.start()

    def _clear_edges(self) -> None:
        for edge in self._edges:
            if shiboken6.isValid(edge):
                edge.set_feedback(None)
        self._edges = []

    def _apply(self, frame: FeedbackFrame | None) -> None:
        """Push ``frame`` onto the items; an idle frame zeroes every
        lit card and stops the timer."""
        lit: set[int] = set()
        if frame is not None:
            fade_ms = max(float(FEEDBACK["flash_ms"]), 1.0)  # type: ignore[arg-type]
            if frame.active is not None:
                lit.add(frame.active)
                self._set_glow(frame.active, frame.glow_level)
            for node_id, remaining in frame.fades.items():
                lit.add(node_id)
                self._set_glow(node_id, frame.glow_level * remaining / fade_ms)
            for edge in self._edges:
                if shiboken6.isValid(edge):
                    edge.set_feedback(frame.progress, frame.glow_level)
        for node_id in self._lit - lit:
            self._set_glow(node_id, 0.0)
        self._lit = lit
        if not lit:
            self._timer.stop()

    def _set_glow(self, node_id: int, level: float) -> None:
        item = self._item(node_id)
        if item is not None:
            item.set_glow(level)

    def _on_tick(self) -> None:
        dt = float(self._clock.restart())
        self._apply(self.state.tick(dt))
