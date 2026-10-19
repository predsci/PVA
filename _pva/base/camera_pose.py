"""Raw camera pose kit: snapshot, replay, and dict (de)serialization.

Pyvista-free on purpose, so the Camera tab and the saved-views store
share it with the offscreen renderer (``base.plot3d`` re-exports these
names) without the tab ever importing pyvista.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CameraPose",
    "read_pose",
    "apply_pose",
    "pose_to_entry",
    "pose_from_entry",
]


@dataclass(frozen=True)
class CameraPose:
    """A plotter's raw camera state -- Cartesian on an XYZ Plotter, raw
    rtp on an RTP one, whichever the plotter itself is currently
    reporting (no conversion either way): this just mirrors
    ``plotter.camera`` verbatim, for later replay (:func:`apply_pose`)
    by an animation render or a saved session."""

    position: tuple[float, float, float]
    focal: tuple[float, float, float]
    up: tuple[float, float, float]
    view_angle: float
    parallel: bool


def read_pose(plotter: Any) -> CameraPose:
    """Snapshot ``plotter.camera``'s current state as a
    :class:`CameraPose`."""
    camera = plotter.camera
    return CameraPose(
        position=tuple(float(c) for c in camera.position),
        focal=tuple(float(c) for c in camera.focal_point),
        up=tuple(float(c) for c in camera.up),
        view_angle=float(camera.view_angle),
        parallel=bool(camera.parallel_projection),
    )


def apply_pose(plotter: Any, pose: CameraPose) -> None:
    """Apply a previously read :class:`CameraPose` back onto
    ``plotter.camera`` verbatim (no ``render()`` call -- callers render
    once after any other per-frame state is applied too)."""
    camera = plotter.camera
    camera.position = pose.position
    camera.focal_point = pose.focal
    camera.up = pose.up
    camera.view_angle = pose.view_angle
    camera.parallel_projection = pose.parallel


def pose_to_entry(pose: CameraPose) -> dict[str, Any]:
    """``pose`` as a plain dict of lists (JSON/YAML-safe) -- the
    session/animation storage shape; see :func:`pose_from_entry` for
    the inverse."""
    return {
        "position": list(pose.position),
        "focal": list(pose.focal),
        "up": list(pose.up),
        "view_angle": pose.view_angle,
        "parallel": pose.parallel,
    }


def pose_from_entry(entry: Mapping[str, Any]) -> CameraPose:
    """The inverse of :func:`pose_to_entry`."""
    return CameraPose(
        position=tuple(float(c) for c in entry["position"]),
        focal=tuple(float(c) for c in entry["focal"]),
        up=tuple(float(c) for c in entry["up"]),
        view_angle=float(entry["view_angle"]),
        parallel=bool(entry["parallel"]),
    )
