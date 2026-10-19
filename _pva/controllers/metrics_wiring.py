"""Binding of the Metrics model to the live graph and viewports.

One helper called wherever a :class:`~_pva.models.metrics.MetricsModel`
is created (``app.py``'s core assembly and its session-load rebuild):
it injects the viewport controller's scene probes and refreshes the
model whenever a node is dirtied or a commit lands, so the Metrics pane
tracks cache clears and new actors without waiting for a pass.
"""

from __future__ import annotations

from ..models.graph import GraphModel
from ..models.metrics import MetricsModel
from .viewport import ViewportController

__all__ = ["bind_metrics"]


def bind_metrics(
    metrics: MetricsModel, graph_model: GraphModel, viewport_ctrl: ViewportController
) -> None:
    """Wire ``metrics`` to ``graph_model`` dirtying and ``viewport_ctrl``
    commits and give it the controller's scene probes."""
    metrics.scene_probe = viewport_ctrl.scene_entries
    metrics.scene_bytes_probe = viewport_ctrl.scene_total_bytes
    graph_model.nodeDirtied.connect(metrics.refresh)
    viewport_ctrl.on_committed = metrics.refresh
