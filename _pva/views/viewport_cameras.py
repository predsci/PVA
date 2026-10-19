"""Window glue between the live 3-D viewports and the session file's
``viewports`` block (:class:`~_pva.base.session.ViewportCamera`).

:func:`collect_viewport_cameras` reads every Plotter's raw camera pose,
armed letterbox aspect, and the Camera pane's View mode / Solar north /
scroll-wheel mode at save time; :func:`restore_viewport_cameras` writes them back after a
load.  The state lives only in the live viewports and the pane -- never
in the :class:`~_pva.base.graph.Graph` -- so a camera move neither marks
the session modified nor enters undo/redo.

Qt-free: the controller, viewport, and pane arguments are duck-typed, and
the pose kit (:mod:`~_pva.base.plot3d`) is the same one animations use.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from ..base.nodes.plotter import PlotterNode
from ..base.plot3d import apply_pose, pose_from_entry, pose_to_entry, read_pose
from ..base.session import ViewportCamera

__all__ = ["collect_viewport_cameras", "restore_viewport_cameras"]


def collect_viewport_cameras(
    viewport_ctrl: Any, camera_tab: Any
) -> list[ViewportCamera]:
    """One :class:`ViewportCamera` per Plotter with a live viewport,
    sorted by Plotter id; a Plotter whose viewport cannot be resolved is
    skipped."""
    graph = viewport_ctrl.graph_model.base
    out: list[ViewportCamera] = []
    for node in sorted(graph.nodes(), key=lambda n: n.id):
        if not isinstance(node, PlotterNode):
            continue
        viewport = viewport_ctrl.viewport_for_plotter(node.id)
        if viewport is None:
            continue
        view, solar, wheel = camera_tab.view_state(node.id)
        out.append(
            ViewportCamera(
                plotter_id=node.id,
                pose=pose_to_entry(read_pose(viewport.plotter)),
                view=view,
                solar_north=solar,
                letterbox=viewport.letterbox_aspect,
                wheel=wheel,
            )
        )
    return out


def restore_viewport_cameras(
    viewport_ctrl: Any,
    camera_tab: Any,
    entries: Sequence[ViewportCamera],
    *,
    log: Callable[[str, str], None] | None = None,
) -> None:
    """Apply saved viewport cameras: each pose and letterbox onto its
    Plotter's viewport (marked fitted, so the loaded graph's first actor
    keeps it), then the pane's per-Plotter View mode / Solar north /
    scroll-wheel mode.  An
    entry whose viewport cannot be resolved is skipped with a warning."""
    for entry in entries:
        viewport = viewport_ctrl.viewport_for_plotter(entry.plotter_id)
        if viewport is None:
            if log is not None:
                log(
                    "warning",
                    f"saved camera for Plotter {entry.plotter_id} skipped: "
                    "no viewport for it",
                )
            continue
        apply_pose(viewport.plotter, pose_from_entry(entry.pose))
        viewport.mark_fitted()
        viewport.set_letterbox(entry.letterbox)
        viewport.plotter.render()
    camera_tab.restore_view_states(
        {
            entry.plotter_id: (entry.view, entry.solar_north, entry.wheel)
            for entry in entries
        }
    )
