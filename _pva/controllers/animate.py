"""AnimateController: preview and render an animation (SCHEMA, "Animations").

Two public operations, both under the usual :class:`~.abc.Controller`
error boundary:

:meth:`~AnimateController.apply_frame` is the Animate editor's Preview
control -- applies one frame's parameter assignments to the *live*
session (the same write seam :class:`~_pva.controllers.macros.
MacroController` uses, :func:`~_pva.base.animation.apply_assignments`)
and requests a pass, so the canvas and viewport show exactly what that
frame would render.

:meth:`~AnimateController.render` never touches the live session's
graph beyond capturing its current camera pose: it snapshots the graph
to a temporary ``.pyv``, launches a headless child process against
that snapshot (:mod:`~_pva.cli`), and streams its stdout progress
protocol back through :attr:`~AnimateController.on_progress` /
:attr:`~AnimateController.on_finished` -- the live session stays fully
interactive while a render runs.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QProcess, QTimer

from ..base.animation import apply_assignments, frame_assignments, frame_count
from ..base.camera_views import CameraViews
from ..base.capture import capture_directory
from ..base.errors import ValidationError
from ..base.graph import Graph
from ..base.nodes.leaves import CameraNode
from ..base.plot3d import pose_to_entry, read_pose
from ..base.session import save_session
from ..base.settings import get_settings
from ..cli import headless_command, parse_progress_line
from ..models.graph import GraphModel
from ..models.terminal import TerminalModel
from .abc import Controller

if TYPE_CHECKING:
    from .history import HistoryController

__all__ = ["AnimateController"]


def _parameter_driven_camera_roots(graph: Graph, plotter_id: int) -> list[int]:
    """Every Camera node wired straight into ``plotter_id``'s ``scene``
    port with no connected producer -- the ordinary evaluation
    scheduler never demands these on its own (it requires a connected
    producer), so a preview that changed one of their parameters must
    demand them explicitly for the camera to actually re-apply."""
    roots: list[int] = []
    for node in graph.nodes():
        if not isinstance(node, CameraNode):
            continue
        wired = any(
            edge.port == "scene" and edge.src_port is None and edge.dst == plotter_id
            for edge in graph.consumers(node.id)
        )
        if wired and not graph.producers(node.id):
            roots.append(node.id)
    return roots


def _default_spawn() -> QProcess:
    return QProcess()


def _default_defer(delay_ms: int, callback: Callable[[], None]) -> None:
    QTimer.singleShot(delay_ms, callback)


#: How long a canceled render child gets to exit after SIGTERM before
#: :meth:`AnimateController.cancel` escalates to SIGKILL.
KILL_GRACE_MS: int = 5000


class AnimateController(Controller):
    """Preview and render saved animations.

    Parameters
    ----------
    graph_model : GraphModel
        The observable graph adapter (animations live on ``graph_model.
        base``).
    dispatch : object
        ``request_pass()`` / ``evaluate_many(ids)`` -- the same
        duck :class:`~_pva.controllers.dispatch.PassDispatch` surface
        every other GUI controller drives evaluation through.
    viewport_for_plotter : callable
        ``(plotter_id) -> viewport | None`` -- resolves a Plotter id to
        its live viewport (``ViewportController.viewport_for_plotter``);
        :meth:`render` reads its ``.plotter.camera`` to capture the
        pose an animation renders with.
    terminal_model : TerminalModel, optional
        Guarded failures and render progress/outcome lines land here.
    history : HistoryController, optional
        When set, :meth:`apply_frame` records a coalesced pre-write
        snapshot per animation id before writing.
    spawn : callable, optional
        ``() -> QProcess``-shaped object -- the seam tests inject a
        recording double through; defaults to a real ``QProcess``
        factory.
    defer : callable, optional
        ``defer(delay_ms, callback)`` -- schedules ``callback`` once
        ``delay_ms`` later; :meth:`cancel` uses it to escalate a
        SIGTERM the child ignored to SIGKILL. Defaults to
        ``QTimer.singleShot``; tests inject a recording double.
    camera_views : CameraViews, optional
        The saved-views store; an animation whose ``camera_view`` names
        one renders from that view's pose instead of the live viewport's.

    Attributes
    ----------
    on_progress : callable or None
        ``on_progress(done, total)`` -- fired for every ``PVA_PROGRESS``
        line the render child prints.
    on_finished : callable or None
        ``on_finished(ok)`` -- fired once the render child exits (``ok``
        iff it exited 0); fires *after* the temporary session and its
        ``.data`` sidecar directory are deleted.
    """

    def __init__(
        self,
        graph_model: GraphModel,
        *,
        dispatch: Any,
        viewport_for_plotter: Callable[[int], Any],
        terminal_model: TerminalModel | None = None,
        history: HistoryController | None = None,
        spawn: Callable[[], Any] | None = None,
        defer: Callable[[int, Callable[[], None]], None] | None = None,
        camera_views: CameraViews | None = None,
    ) -> None:
        super().__init__(graph_model, terminal_model)
        self._dispatch = dispatch
        self._viewport_for_plotter = viewport_for_plotter
        self.history = history
        self._spawn = spawn if spawn is not None else _default_spawn
        self._defer = defer if defer is not None else _default_defer
        self._camera_views = camera_views
        self._process: Any | None = None
        self._scratch_dir: Path | None = None
        self._stdout_buffer = ""
        self.on_progress: Callable[[int, int], None] | None = None
        self.on_finished: Callable[[bool], None] | None = None

    # -- preview -------------------------------------------------------------

    def apply_frame(self, anim_id: int, index: int) -> bool:
        """Apply frame ``index``'s parameter assignments to the live
        session and request a pass (the Animate editor's Preview
        control).

        Returns
        -------
        bool
            ``False`` on a guarded failure (unknown animation, frame
            index out of range, ...); ``True`` otherwise.
        """

        def _apply() -> int:
            graph = self.graph_model.base
            anim = graph.animation(anim_id)
            if not anim.drivers:
                raise ValidationError("animation: no drivers to animate")
            frames = frame_assignments(anim, graph)
            if not (0 <= index < len(frames)):
                raise ValidationError(
                    f"animation {anim_id}: frame {index} out of range "
                    f"[0, {len(frames)})"
                )
            if self.history is not None:
                self.history.record("Animate preview", key=("animate", anim_id))
            apply_assignments(graph, frames[index])
            return (
                anim.plotter_id
                if anim.plotter_id is not None
                else graph.main_plotter_id
            )

        ok, plotter_id = self.guard(_apply, context="animate")
        if not ok:
            return False
        self._dispatch.request_pass()
        if plotter_id is not None:
            cam_roots = _parameter_driven_camera_roots(
                self.graph_model.base, plotter_id
            )
            if cam_roots:
                self._dispatch.evaluate_many(cam_roots)
        return True

    # -- render ----------------------------------------------------------------

    @property
    def running(self) -> bool:
        """True while a render child process is in flight."""
        return self._process is not None

    def render(self, anim_id: int) -> bool:
        """Launch a headless render of animation ``anim_id`` in a child
        process, against a temporary snapshot of the live session.

        Refuses (returns ``False``, logs) while another render is
        already running, or on any guarded failure preparing the
        snapshot (unknown animation, no drivers, no Plotter/viewport
        to capture the camera from, the animation fails validation).
        """
        if self.running:
            self.log("error", "a render is already running", title="animate")
            return False

        def _prepare() -> Any:
            graph = self.graph_model.base
            anim = graph.animation(anim_id)
            if not anim.drivers:
                raise ValidationError("animation: no drivers to animate")
            plotter_id = (
                anim.plotter_id
                if anim.plotter_id is not None
                else graph.main_plotter_id
            )
            if plotter_id is None:
                raise ValidationError(
                    "animation: no Plotter to render (no main Plotter set)"
                )
            pose_entry: dict[str, Any] | None = None
            if anim.camera_view is not None:
                view = (
                    self._camera_views.get(anim.camera_view)
                    if self._camera_views is not None
                    else None
                )
                if view is not None:
                    pose_entry = dict(view.pose)
                else:
                    self.log(
                        "warning",
                        f"saved view {anim.camera_view!r} not found; "
                        "rendering from the live viewport",
                        title="animate",
                    )
            if pose_entry is None:
                viewport = self._viewport_for_plotter(plotter_id)
                if viewport is None:
                    raise ValidationError(
                        f"animation: Plotter {plotter_id} has no live viewport"
                    )
                pose_entry = pose_to_entry(read_pose(viewport.plotter))
            self.graph_model.update_animation(anim_id, camera=pose_entry)
            return graph.animation(anim_id)

        ok, anim = self.guard(_prepare, context="animate")
        if not ok:
            return False

        settings = get_settings()
        jobs = int(settings.get("capture.jobs"))
        scratch = Path(tempfile.mkdtemp(prefix="pva-animate-"))
        session_path = scratch / "session.pyv"
        save_session(self.graph_model.base, session_path)

        args = [
            "--headless",
            str(session_path),
            "--animate",
            anim.name,
            "--jobs",
            str(jobs),
        ]
        if anim.output:
            out_display = anim.output
        else:
            out_display = str(capture_directory(settings) / f"{anim.name}.mp4")
            args += ["--out", out_display]

        process = self._spawn()
        process.readyReadStandardOutput.connect(lambda: self._on_stdout(process))
        process.finished.connect(self._on_process_finished)
        process.errorOccurred.connect(
            lambda error: self._on_process_error(process, error)
        )
        self._process = process
        self._scratch_dir = scratch
        self._stdout_buffer = ""
        self.log(
            "info",
            f"rendering {frame_count(anim)} frames -> {out_display}",
            title="animate",
        )
        command = headless_command()
        process.start(command[0], [*command[1:], *args])
        return True

    def cancel(self) -> None:
        """Terminate the in-flight render child (SIGTERM -- lets its
        own handler terminate its worker pool cleanly), escalating to
        SIGKILL if it is still running :data:`KILL_GRACE_MS` later; a
        no-op while nothing is running."""
        process = self._process
        if process is None:
            return
        process.terminate()
        self._defer(KILL_GRACE_MS, lambda: self._kill_if_still_running(process))

    def _kill_if_still_running(self, process: Any) -> None:
        """SIGKILL ``process`` if it is still the in-flight render child
        (a stuck child never reaches ``finished`` on its own, which
        would leave the render marked as running forever)."""
        if self._process is process:
            process.kill()

    # -- process plumbing --------------------------------------------------

    def _on_stdout(self, process: Any) -> None:
        chunk = bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._stdout_buffer += chunk
        lines = self._stdout_buffer.split("\n")
        self._stdout_buffer = lines.pop()  # last, possibly-partial line stays buffered
        for line in lines:
            self._handle_progress_line(line)

    def _handle_progress_line(self, line: str) -> None:
        parsed = parse_progress_line(line)
        if parsed is None:
            return
        if parsed[0] == "PVA_PROGRESS":
            if self.on_progress is not None:
                self.on_progress(int(parsed[1]), int(parsed[2]))
        elif parsed[0] == "PVA_JOBS":
            jobs, footprint_mb, available_mb = (int(p) for p in parsed[1:])
            footprint_gb = footprint_mb / 1024
            available_gb = available_mb / 1024
            self.log(
                "info",
                f"{jobs} render worker(s): first frame ≈ {footprint_gb:.1f} GB, "
                f"{available_gb:.1f} GB available",
                title="animate",
            )
        elif parsed[0] == "PVA_FRAMES":
            self.log("info", f"frames kept in {parsed[1]}", title="animate")
        elif parsed[0] == "PVA_DONE":
            self.log("info", parsed[1], title="animate")
        elif parsed[0] == "PVA_ERROR":
            self.log("error", parsed[1], title="animate")

    def _on_process_error(self, process: Any, error: Any) -> None:
        """A child that never started emits ``errorOccurred`` without a
        following ``finished``; treat it as a failed render so the
        controller (and the editor's progress bar) do not stay busy
        forever.  Every other error kind is followed by ``finished``
        and is handled there."""
        if error != QProcess.ProcessError.FailedToStart or self._process is not process:
            return
        self.log("error", "render process failed to start", title="animate")
        self._on_process_finished(-1, None)

    def _on_process_finished(self, exit_code: int, _exit_status: Any) -> None:
        if self._stdout_buffer:
            self._handle_progress_line(self._stdout_buffer)
            self._stdout_buffer = ""
        self._process = None
        ok = exit_code == 0
        scratch, self._scratch_dir = self._scratch_dir, None
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
        if self.on_finished is not None:
            self.on_finished(ok)
