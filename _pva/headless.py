"""The headless renderer: screenshot, export-scene and animate modes
(SCHEMA, "Headless mode").

Runs with no ``QApplication`` and never imports PySide6/pyvistaqt --
:func:`run_headless` is the whole entry point, called from
``_pva.run.main`` once :func:`~_pva.cli.parse_headless` confirms a
``--headless`` invocation.  A screenshot renders one frame and writes
one PNG; an export-scene run renders one frame and writes a glTF file
plus a styling sidecar (:mod:`~_pva.base.scene_export`); an animate render
renders its first frame in the parent
process (:func:`_render_first_frame` -- this also settles the shared
camera pose and measures the process tree's memory footprint) and
fans the rest out over ``multiprocessing`` worker processes
(:func:`_render_chunk`, a module-level function so it is picklable for
``spawn``), each re-loading the session independently, then assembles
the frame sequence with ffmpeg.  The worker count is never just the
configured/CPU-derived ceiling: :func:`resolve_jobs` also caps it
against available memory, sized from the first frame's measured
footprint, and prints the decision as a ``PVA_JOBS <jobs>
<footprint_mb> <available_mb>`` stdout line before any worker starts.
The rest of the stdout protocol is ``PVA_PROGRESS <done> <total>``,
``PVA_FRAMES <dir>`` (where kept frames went), ``PVA_DONE <path>`` and
``PVA_ERROR <message>``.

:class:`HeadlessScene` mirrors ``ViewportController.on_commit``'s
per-root dispatch (RenderSpec -> execute, CameraSpec -> apply, ``None``
-> remove) over a :class:`~_pva.base.plot3d.OffscreenViewport` instead
of the live Qt viewport, with no pending/opacity bookkeeping -- a
headless render either shows a node's actor or does not.  Besides the
render roots (Plots and Cameras), every frame first writes each
Exporter with Auto Export on that is dirty (:func:`export_roots`), as
the live app does after a pass, so a session whose readers consume an
Auto Export's files renders the same headless.
"""

from __future__ import annotations

import functools
import gc
import math
import multiprocessing
import multiprocessing.pool
import os
import resource
import signal
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import psutil
import pyvista as pv
import yaml

from .base.animation import (
    Animation,
    animation_entry,
    animation_from_entry,
    apply_assignments,
    checked_animation_entry,
    clear_frames,
    find_ffmpeg,
    ffmpeg_command,
    frame_assignments,
    frames_directory,
    frames_kept,
    validate_animation,
)
from .base.camera_views import CameraView, load_camera_views
from .base.capture import capture_directory
from .base.errors import PvaError
from .base.graph import Graph
from .base.nodes.leaves import CameraNode, ExporterNode, PlotNode
from .base.nodes.plotter import PlotterNode
from .base.plot3d import (
    CameraPose,
    OffscreenViewport,
    apply_plotter_params,
    apply_pose,
    pose_from_entry,
    pose_to_entry,
    read_pose,
)
from .base.plotter_theme import load_plotter_theme
from .base.render import CameraSpec, RenderSpec
from .base.session import (
    ViewportCamera,
    graph_from_document,
    load_session,
    read_session_document,
    viewports_from_document,
)
from .base.scene_export import export_scene
from .base.settings import Settings, load_user_settings
from .cli import HeadlessArgs

__all__ = [
    "render_roots",
    "HeadlessScene",
    "run_headless",
    "frame_footprint_bytes",
    "resolve_jobs",
]

#: Default screenshot size when neither ``--size`` nor (n/a for
#: screenshots) an animation supplies one.
_DEFAULT_SIZE = (1280, 720)

#: ``HeadlessScene.render_frame``'s "never committed this root before"
#: sentinel -- distinct from a legitimate ``None`` payload (remove the
#: actor), which a plain ``dict.get(root)`` default would otherwise be
#: mistaken for on a root's very first frame.
_UNSET = object()


class _Terminated(Exception):
    """Raised from the installed ``SIGTERM`` handler -- caught
    alongside ``KeyboardInterrupt`` (``SIGINT``) to exit 130 and, for
    an in-flight animate render, terminate the worker pool."""


def _raise_terminated(signum: int, frame: Any) -> None:
    raise _Terminated()


def _worker_init() -> None:
    """Run in every frame worker at start: make ``SIGTERM`` (what a
    pool ``terminate()`` sends) exit through ``SystemExit`` so the
    worker's ``atexit`` handlers run -- a node that owns a child
    process of its own (the mapfl tracer) closes it on the way out
    instead of leaving it orphaned."""
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))


_SPAWN = multiprocessing.get_context("spawn")


class _NoDaemonProcess(_SPAWN.Process):  # type: ignore[name-defined, misc]
    """A spawn-context worker process that is never daemonic (module
    level so ``spawn`` can pickle it by qualified name)."""

    @property
    def daemon(self) -> bool:
        return False

    @daemon.setter
    def daemon(self, value: bool) -> None:
        pass


class _NoDaemonContext(type(_SPAWN)):  # type: ignore[misc]
    Process = _NoDaemonProcess


def _worker_pool(jobs: int) -> multiprocessing.pool.Pool:
    """A spawn-context pool whose workers are **not** daemonic.

    Pool workers are daemonic by default, and Python refuses to let a
    daemonic process start children -- but rendering a frame may
    evaluate a node that starts its own child process (the Tracer's
    mapfl process), which then fails with "daemonic processes are not
    allowed to have children".  Forcing ``daemon`` to ``False`` on the
    worker class lifts that restriction; ``terminate()`` still stops
    the workers, and :func:`_worker_init` lets them shut their own
    children down on the way out.
    """
    return multiprocessing.pool.Pool(
        jobs, initializer=_worker_init, context=_NoDaemonContext()
    )


# ---------------------------------------------------------------------------
# Demand roots (the headless twin of EvaluationScheduler.demand_roots)
# ---------------------------------------------------------------------------


def _wired_to_plotter(graph: Graph, node_id: int, plotter_id: int) -> bool:
    """True iff ``node_id``'s output reaches Plotter ``plotter_id``'s
    ``scene`` port directly (a whole-payload edge, not an event edge)."""
    for edge in graph.consumers(node_id):
        if edge.port == "scene" and edge.src_port is None and edge.dst == plotter_id:
            return True
    return False


def render_roots(graph: Graph, plotter_id: int) -> list[int]:
    """The demand roots for one headless render of Plotter
    ``plotter_id``: every visible :class:`~.base.nodes.leaves.PlotNode`
    and every active :class:`~.base.nodes.leaves.CameraNode` wired
    straight into its ``scene`` port.

    Unlike :meth:`~_pva.controllers.worker.EvaluationScheduler.
    demand_roots`, a Camera node needs no connected producer here --
    its own parameters drive it entirely (no live interactive camera
    to fall back on headless), so an active, wired Camera is always a
    root regardless of what (if anything) feeds its ports.  Exporters
    are not render roots; :func:`export_roots` lists them.
    """
    roots: list[int] = []
    seen: set[int] = set()
    for node in graph.nodes():
        if isinstance(node, PlotNode):
            wanted = node.visible and _wired_to_plotter(graph, node.id, plotter_id)
        elif isinstance(node, CameraNode):
            wanted = node.active and _wired_to_plotter(graph, node.id, plotter_id)
        else:
            wanted = False
        if wanted and node.id not in seen:
            seen.add(node.id)
            roots.append(node.id)
    return roots


def export_roots(graph: Graph) -> list[int]:
    """Every Exporter with Auto Export on and a connected ``x``
    producer, in graph order -- the headless twin of
    :meth:`~_pva.controllers.worker.EvaluationScheduler.demand_roots`'
    exporter branch."""
    return [
        node.id
        for node in graph.nodes()
        if isinstance(node, ExporterNode) and node.auto and graph.producers(node.id)
    ]


# ---------------------------------------------------------------------------
# HeadlessScene: one Plotter's offscreen viewport over a loaded graph
# ---------------------------------------------------------------------------


class HeadlessScene:
    """One Plotter's headless render surface: a graph, its demand
    roots, and the :class:`~_pva.base.plot3d.OffscreenViewport` their
    payloads commit to.

    Parameters
    ----------
    graph : Graph
        The loaded session graph.
    plotter_node : PlotterNode
        The target Plotter (drives ``frame`` and, once per scene,
        :func:`~_pva.base.plot3d.apply_plotter_params`).
    roots : list of int
        This Plotter's demand roots (:func:`render_roots`).
    window_size : (int, int)
        The offscreen render window's size in pixels.
    pose : CameraPose, optional
        A fixed camera pose applied after each frame's own commits,
        but only for as long as no active CameraSpec has ever been
        committed in this scene (a Camera node's own placement always
        wins once one has been seen, even on a later frame where
        nothing new was committed) -- keeping every frame of an
        animation with no Camera node on the same view instead of each
        one independently auto-fitting.  The precedence is an active
        Camera node, then an animation's recorded ``camera``, then the
        session's saved viewport pose, then auto-fit; the caller
        resolves the last three into this one pose.
    letterbox : float, optional
        The saved viewport's letterbox aspect, applied once on the first
        frame (after the plotter params, before any camera); an active
        CameraSpec's own letterbox call still wins afterward, as in the
        GUI.
    viewport : object, optional
        Injectable in place of a real :class:`~_pva.base.plot3d.
        OffscreenViewport` -- anything satisfying its duck (used by
        tests that exercise :meth:`render_frame`'s dispatch/skip logic
        without constructing an offscreen VTK plotter).
    """

    def __init__(
        self,
        graph: Graph,
        plotter_node: PlotterNode,
        roots: list[int],
        *,
        window_size: tuple[int, int],
        pose: CameraPose | None = None,
        letterbox: float | None = None,
        viewport: Any | None = None,
    ) -> None:
        self.graph = graph
        self.plotter_node = plotter_node
        self.roots = roots
        self.viewport = (
            OffscreenViewport(frame=plotter_node.frame, window_size=window_size)
            if viewport is None
            else viewport
        )
        self.pose = pose
        self.letterbox = letterbox
        self.export_roots = export_roots(graph)
        self.last_payloads: dict[int, object] = {}
        self._params_applied = False
        self._last_camera: CameraSpec | None = None

    def render_frame(self, assignments: Iterable[Any] = ()) -> Any:
        """Apply ``assignments``, write the dirty Auto Export
        exporters, evaluate this scene's demand roots, and commit every
        changed root payload to the viewport.

        Each exporter in :attr:`export_roots` that is dirty is
        evaluated with its producer and written (one ``export:`` line
        on stderr per exporter); the written files then dirty any
        reader watching them, which the render evaluation that follows
        picks up.  A clean exporter writes nothing, so an animation
        writes only when a driver dirties the chain -- per process:
        every parallel animation worker reloads the session, so each
        writes once on its first frame, and a driver that reaches an
        export root makes workers write the same files concurrently.

        Camera commits are held until every render spec and the
        one-shot plotter params (:func:`~_pva.base.plot3d.
        apply_plotter_params`) have committed, so a scene's first fit
        (the first actor added with ``reset_camera=True``) or the sun
        glyph's own camera reset can never displace a Camera node's
        placement. A frame with no new active CameraSpec re-applies
        the most recent one this scene has committed, if any; only an
        animation that has never committed an active CameraSpec falls
        back to ``self.pose``.

        Raises
        ------
        PvaError
            Any root, or an auto export, failed -- named by the failing
            node's current title and its recorded message.
        """
        apply_assignments(self.graph, assignments)
        self._run_auto_exports()
        result = self.graph.evaluate(self.roots)
        if result.failed:
            nid, message = next(iter(result.failed.items()))
            title = self.graph.node(nid).title if nid in self.graph else str(nid)
            raise PvaError(f"{title}: {message}")

        camera_specs: list[CameraSpec] = []
        for root in self.roots:
            if root not in result.root_payloads:
                continue
            payload = result.root_payloads[root]
            if payload is self.last_payloads.get(root, _UNSET):
                continue
            self.last_payloads[root] = payload
            if isinstance(payload, RenderSpec):
                self.viewport.execute_spec(payload)
            elif isinstance(payload, CameraSpec):
                camera_specs.append(payload)
            elif payload is None:
                self.viewport.remove_actor(root)

        if not self._params_applied:
            apply_plotter_params(self.viewport, self.plotter_node)
            self._params_applied = True
            if self.letterbox is not None:
                self.viewport._apply_letterbox(self.letterbox)

        committed_camera = False
        for spec in camera_specs:
            self.viewport.apply_camera(spec)
            if spec.active:
                self._last_camera = spec
                committed_camera = True

        if not committed_camera:
            if self._last_camera is not None:
                self.viewport.apply_camera(self._last_camera)
            elif self.pose is not None:
                apply_pose(self.viewport.plotter, self.pose)
        self.viewport.plotter.render()
        return result

    def _run_auto_exports(self) -> None:
        """Write each dirty exporter in :attr:`export_roots`, then
        dirty the readers of the files written.

        Raises
        ------
        PvaError
            An exporter's input failed to evaluate (named by the failing
            node's title) or the write failed, including an unwritable
            folder (named by the exporter's title).
        """
        graph = self.graph
        for nid in self.export_roots:
            if nid not in graph:
                continue
            node = graph.node(nid)
            if not isinstance(node, ExporterNode) or not node.dirty:
                continue
            producers = graph.producers(nid)
            if not producers:
                continue
            src = producers[0].src
            result = graph.evaluate([nid, src])
            if result.failed:
                failed_id, message = next(iter(result.failed.items()))
                title = (
                    graph.node(failed_id).title if failed_id in graph else str(failed_id)
                )
                raise PvaError(f"{title}: {message}")
            if src not in result.root_payloads:
                raise PvaError(
                    f"{node.title}: export aborted: the exporter's input "
                    "could not be evaluated"
                )
            try:
                written = node.perform_export(
                    result.root_payloads[src],
                    None,
                    protected=graph.files_read_upstream(nid),
                )
            except (PvaError, OSError) as exc:
                raise PvaError(f"{node.title}: {exc}") from exc
            print(f"export: {written.message}", file=sys.stderr, flush=True)
            if written.paths:
                graph.files_changed(written.paths)

    def screenshot(self, path: Any, **kwargs: Any) -> Path:
        """Capture the current frame to ``path`` (PNG)."""
        return self.viewport.screenshot(path, **kwargs)

    def close(self) -> None:
        self.viewport.close()


def _build_scene(
    graph: Graph,
    plotter_id: int,
    window_size: tuple[int, int],
    *,
    pose: CameraPose | None = None,
    letterbox: float | None = None,
) -> HeadlessScene:
    plotter_node = graph.node(plotter_id)
    if not isinstance(plotter_node, PlotterNode):
        raise PvaError(f"node {plotter_id} is not a Plotter")
    roots = render_roots(graph, plotter_id)
    return HeadlessScene(
        graph,
        plotter_node,
        roots,
        window_size=window_size,
        pose=pose,
        letterbox=letterbox,
    )


# ---------------------------------------------------------------------------
# Animate mode: multiprocessing frame rendering
# ---------------------------------------------------------------------------


def _render_indices(
    scene: HeadlessScene,
    assignments: list[Any],
    frame_indices: Iterable[int],
    frames_dir: Path,
) -> None:
    """Render each of ``frame_indices`` against ``scene`` and save it
    to ``frames_dir/frame-%05d.png`` -- the one frame-naming
    implementation shared by :func:`_render_chunk` (a worker's whole
    chunk) and :func:`_render_first_frame` (frame 0 alone, rendered in
    the parent)."""
    for index in frame_indices:
        scene.render_frame(assignments[index])
        scene.screenshot(
            frames_dir / f"frame-{index:05d}.png",
            scale=1,
            transparent_background=False,
        )


def _render_chunk(
    session_path: str,
    anim_entry: dict[str, Any],
    pose_entry: dict[str, Any] | None,
    size: tuple[int, int],
    frame_indices: list[int],
    frames_dir: str,
    letterbox: float | None = None,
) -> int:
    """Render ``frame_indices`` (a contiguous chunk of one animation's
    frames) to ``frames_dir/frame-%05d.png``, in a fresh process: the
    ``multiprocessing`` worker target, and, called directly (no pool),
    the ``--jobs 1`` in-process path too -- one implementation either
    way.

    Re-loads the session from ``session_path`` (a Graph is not
    ``multiprocessing``-safe) and re-seeds settings/theme, since a
    spawned worker starts with none of the parent's process state.

    Returns
    -------
    int
        ``len(frame_indices)`` -- the caller's progress increment.
    """
    load_user_settings()
    load_plotter_theme()
    pv.OFF_SCREEN = True
    graph = load_session(session_path)
    anim = animation_from_entry(checked_animation_entry(anim_entry))
    plotter_id = (
        anim.plotter_id if anim.plotter_id is not None else graph.main_plotter_id
    )
    pose = pose_from_entry(pose_entry) if pose_entry is not None else None
    scene = _build_scene(graph, plotter_id, size, pose=pose, letterbox=letterbox)
    assignments = frame_assignments(anim, graph)
    _render_indices(scene, assignments, frame_indices, Path(frames_dir))
    scene.close()
    return len(frame_indices)


def _resolve_animation(graph: Graph, animate_arg: str) -> Animation:
    """Resolve ``--animate``'s argument to an :class:`Animation`: a
    blank string is the session's one and only saved animation; else a
    saved animation's name; else a YAML spec file (the same entry
    shape :func:`~_pva.base.animation.animation_entry` writes),
    validated against ``graph`` without being stored on it.

    Raises
    ------
    PvaError
        Blank with zero or multiple saved animations, or a non-blank
        name that matches neither a saved animation nor an existing
        file.
    """
    if animate_arg == "":
        anims = graph.animations()
        if len(anims) != 1:
            raise PvaError(
                "--animate with no name requires exactly one saved animation "
                f"in the session (found {len(anims)})"
            )
        return anims[0]
    found = graph.animation_named(animate_arg)
    if found is not None:
        return found
    path = Path(animate_arg)
    if path.is_file():
        with path.open(encoding="utf-8") as handle:
            entry = yaml.safe_load(handle)
        anim = animation_from_entry(checked_animation_entry(entry))
        validate_animation(graph, anim)
        return anim
    raise PvaError(f"no animation named {animate_arg!r} and no such spec file")


def frame_footprint_bytes() -> int:
    """This process's rendered-frame footprint in bytes: its own peak
    RSS (``resource.getrusage(RUSAGE_SELF).ru_maxrss`` -- bytes on
    macOS, KiB everywhere else, normalized by ``sys.platform``) plus
    the current RSS of every child process it has started and not yet
    reaped (a Tracer's mapfl subprocess retains its own working set, so
    its live RSS at this point is its steady footprint).

    Never raises: a child that has already exited or is otherwise
    unreadable (``psutil.NoSuchProcess``/``AccessDenied``) contributes
    nothing.
    """
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    parent_bytes = ru_maxrss if sys.platform == "darwin" else ru_maxrss * 1024
    children_bytes = 0
    try:
        children = psutil.Process().children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        children = []
    for child in children:
        try:
            children_bytes += child.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return parent_bytes + children_bytes


def resolve_jobs(
    configured: int,
    n_remaining: int,
    *,
    footprint: int,
    available: int,
    cpu_count: int,
    headroom: float = 0.8,
) -> int:
    """The worker-pool size for the remaining frames: never above
    ``configured`` (an explicit ``--jobs``/``capture.jobs`` is a
    ceiling, never exceeded; ``0`` falls back to half ``cpu_count``),
    never above what ``available`` memory allows at ``footprint``
    bytes per worker (``headroom`` keeps a margin under the reported
    available figure), and never above the number of frames actually
    left to render.  Always at least 1; a zero-or-unknown ``footprint``
    skips the memory cap and defers to ``configured`` alone.
    """
    ceiling = configured or max(1, cpu_count // 2)
    if footprint > 0:
        by_memory = max(1, int(available * headroom // footprint))
    else:
        by_memory = ceiling
    return max(1, min(ceiling, by_memory, n_remaining))


def _pinned_view(
    anim: Animation, views: dict[str, CameraView] | None
) -> tuple[dict[str, Any] | None, float | None]:
    """The ``(pose entry, letterbox)`` an animation pins itself to: the
    saved view named by ``anim.camera_view`` (its pose and letterbox),
    else the recorded ``anim.camera`` (no letterbox), else
    ``(None, None)``.  A name absent from ``views`` prints one warning
    to stderr and falls through to the recorded pose."""
    if anim.camera_view is not None:
        view = (views or {}).get(anim.camera_view)
        if view is not None:
            return dict(view.pose), view.letterbox
        print(
            f"warning: saved camera view {anim.camera_view!r} not found; "
            "using the recorded camera",
            file=sys.stderr,
            flush=True,
        )
    if anim.camera is not None:
        return anim.camera, None
    return None, None


def _initial_view(
    anim: Animation,
    fallback: ViewportCamera | None,
    views: dict[str, CameraView] | None = None,
) -> tuple[dict[str, Any] | None, float | None]:
    """The ``(pose entry, letterbox)`` a headless render starts from.

    Precedence: an active Camera node (always first -- applied by
    :class:`HeadlessScene` and never reaching this function), then the
    saved view named by ``anim.camera_view``, then the animation's
    recorded ``camera``, then the session's saved viewport entry for the
    Plotter, then ``(None, None)`` (auto-fit)."""
    pose, letterbox = _pinned_view(anim, views)
    if pose is not None:
        return pose, letterbox
    if fallback is not None:
        return fallback.pose, fallback.letterbox
    return None, None


def _render_first_frame(
    graph: Graph,
    anim: Animation,
    plotter_id: int,
    size: tuple[int, int],
    assignments: list[Any],
    frames_dir: Path,
    initial: tuple[dict[str, Any] | None, float | None, bool] = (None, None, False),
) -> tuple[dict[str, Any] | None, int]:
    """Render frame 0 in the parent process and return
    ``(pose_entry, footprint)``.

    Establishes the camera pose every worker renders the rest of the
    animation with: ``initial`` is ``(pose entry, letterbox, pinned)``
    from :func:`_initial_view`; a pinned pose (a saved view or the
    recorded ``anim.camera``) is applied and returned unchanged;
    otherwise the session's saved viewport pose, if ``initial`` carries
    one, is applied; otherwise this frame's own auto-fit settles the
    pose.  Either way the pose is then read
    back and returned -- without a shared pose
    each worker's first frame would auto-fit its own camera
    independently, jittering the view across chunk boundaries.  Also
    measures this process's rendered-frame footprint
    (:func:`frame_footprint_bytes`) so :func:`resolve_jobs` can size the
    worker pool against available memory, and writes
    ``frame-00000.png`` so the sequence is complete without any worker
    re-rendering it.

    The parent's own copy of the graph is released before returning
    (every node's cache cleared and disposed, the scene itself dropped,
    then a garbage-collection pass) -- once the pose and footprint are
    known, the parent holds this graph only to relay progress and
    assemble the final movie, not to keep re-evaluating it.
    """
    pose_source, letterbox, pinned = initial
    pose = pose_from_entry(pose_source) if pose_source is not None else None
    scene = _build_scene(graph, plotter_id, size, pose=pose, letterbox=letterbox)
    _render_indices(scene, assignments, [0], frames_dir)
    if pinned and pose_source is not None:
        pose_entry = pose_source
    else:
        pose_entry = pose_to_entry(read_pose(scene.viewport.plotter))
    footprint = frame_footprint_bytes()
    scene.close()
    for node in graph.nodes():
        node.clear_cache()
        node.dispose()
    del scene
    gc.collect()
    return pose_entry, footprint


def _run_animate(
    args: HeadlessArgs,
    settings: Settings,
    graph: Graph,
    saved: dict[int, ViewportCamera] | None = None,
) -> int:
    """Render ``args.animate``'s frames and assemble them with ffmpeg.

    Frames are kept when ``--keep-frames`` or ``anim.keep_frames`` is
    set, and always when no movie is assembled (``anim.encode`` false or
    ``--frames-only``).  The frames folder is, in order: an explicit
    ``--frames-dir``; else, when kept, ``<movie stem>-frames`` beside the
    movie; else a fresh ``tempfile`` scratch folder.  An explicit or
    sibling folder has its stale ``frame-*.png`` files cleared first
    (other files are left alone).  A scratch folder is removed on
    success and on cancel; a failure to find or run ffmpeg keeps the
    frames and names the folder.  A kept folder is reported as ``PVA_FRAMES
    <dir>`` before ``PVA_DONE <movie>``; a frames-only render never looks
    up ffmpeg and finishes with ``PVA_DONE <frames folder>``.
    """
    anim = _resolve_animation(graph, args.animate or "")
    validate_animation(graph, anim)
    if not anim.drivers:
        raise PvaError("animation has no drivers")
    plotter_id = (
        anim.plotter_id if anim.plotter_id is not None else graph.main_plotter_id
    )
    if plotter_id is None or plotter_id not in graph:
        raise PvaError("animation has no Plotter to render (no main Plotter set)")

    width, height = args.size or (anim.width, anim.height)
    size = (width, height)
    if anim.output:
        out = Path(anim.output)
    else:
        out = capture_directory(settings) / f"{anim.name}.mp4"
    out = args.out or out
    encode = anim.encode and not args.frames_only
    keep = bool(args.keep_frames or frames_kept(anim) or not encode)
    if args.frames_dir:
        frames_dir = Path(args.frames_dir)
        clear_frames(frames_dir)
    elif keep:
        frames_dir = frames_directory(out)
        clear_frames(frames_dir)
    else:
        frames_dir = Path(tempfile.mkdtemp(prefix="pva-animate-"))

    try:
        assignments = frame_assignments(anim, graph)
        # len(assignments), not frame_count(anim) -- frame_count infers
        # a window driver's length from the stored Python type of its
        # start/stop (graph-free, for a live caption while a driver is
        # still being edited); assignments is already the real,
        # authoritative per-frame list frame_assignments built, so
        # sizing the chunk math from it can never silently under- or
        # over-count a driver whose types confuse that inference.
        n = len(assignments)

        fallback = (saved or {}).get(plotter_id)
        views = {view.name: view for view in load_camera_views()}
        pinned = anim.camera is not None or anim.camera_view in views
        pose_source, letterbox = _initial_view(anim, fallback, views)
        pose_entry, footprint = _render_first_frame(
            graph,
            anim,
            plotter_id,
            size,
            assignments,
            frames_dir,
            (pose_source, letterbox, pinned),
        )
        done = 1
        print(f"PVA_PROGRESS {done} {n}", flush=True)

        remaining = list(range(1, n))
        if remaining:
            configured = args.jobs or int(settings.get("capture.jobs"))
            available = psutil.virtual_memory().available
            jobs = resolve_jobs(
                configured,
                len(remaining),
                footprint=footprint,
                available=available,
                cpu_count=os.cpu_count() or 2,
            )
            footprint_mb = footprint // (1024 * 1024)
            available_mb = available // (1024 * 1024)
            print(f"PVA_JOBS {jobs} {footprint_mb} {available_mb}", flush=True)

            chunk_size = max(1, math.ceil(len(remaining) / (jobs * 4)))
            chunks = [
                remaining[i : i + chunk_size]
                for i in range(0, len(remaining), chunk_size)
            ]

            anim_entry = animation_entry(anim)
            session_path = str(args.session)
            frames_dir_str = str(frames_dir)
            render = functools.partial(
                _render_chunk,
                session_path,
                anim_entry,
                pose_entry,
                size,
                frames_dir=frames_dir_str,
                letterbox=letterbox,
            )

            if jobs == 1:
                for chunk in chunks:
                    done += render(chunk)
                    print(f"PVA_PROGRESS {done} {n}", flush=True)
            else:
                with _worker_pool(jobs) as pool:
                    for rendered in pool.imap_unordered(render, chunks):
                        done += rendered
                        print(f"PVA_PROGRESS {done} {n}", flush=True)
    except (KeyboardInterrupt, _Terminated):
        # A canceled render (SIGTERM/SIGINT, run_headless's own handler)
        # must not leave a half-rendered frames directory behind --
        # the same keep-frames rule the success path below applies.
        if not keep:
            shutil.rmtree(frames_dir, ignore_errors=True)
        raise

    if not encode:
        print(f"PVA_DONE {frames_dir}", flush=True)
        return 0

    try:
        ffmpeg = find_ffmpeg(settings)
        command = ffmpeg_command(ffmpeg, anim, frames_dir, out)
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=False)
        except OSError as exc:
            raise PvaError(f"ffmpeg could not be started ({ffmpeg}): {exc}") from exc
        if result.returncode != 0:
            tail = " | ".join(result.stderr.strip().splitlines()[-10:])
            raise PvaError(f"ffmpeg failed (exit {result.returncode}): {tail}")
    except PvaError as exc:
        # Lookup or encode failed -- the rendered frames are the only
        # record of the work done so far, so they are kept regardless
        # of keep (below, the rmtree only runs on success).
        raise PvaError(f"{exc}; rendered frames kept in {frames_dir}") from exc
    if keep:
        print(f"PVA_FRAMES {frames_dir}", flush=True)
    else:
        shutil.rmtree(frames_dir, ignore_errors=True)
    print(f"PVA_DONE {out}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Screenshot mode
# ---------------------------------------------------------------------------


def _render_target(
    args: HeadlessArgs,
    graph: Graph,
    saved: dict[int, ViewportCamera] | None,
) -> tuple[int, HeadlessScene]:
    """Build the target Plotter's scene, render its one frame, and apply
    ``--zoom`` -- the setup shared by screenshot and export-scene modes."""
    plotter_id = args.plotter if args.plotter is not None else graph.main_plotter_id
    if plotter_id is None or plotter_id not in graph:
        raise PvaError(
            "no Plotter to render (no main Plotter set and none given via --plotter)"
        )
    size = args.size or _DEFAULT_SIZE
    entry = (saved or {}).get(plotter_id)
    pose = pose_from_entry(entry.pose) if entry is not None else None
    letterbox = entry.letterbox if entry is not None else None
    scene = _build_scene(graph, plotter_id, size, pose=pose, letterbox=letterbox)
    scene.render_frame()
    if args.zoom != 1.0:
        scene.viewport.plotter.camera.zoom(args.zoom)
        scene.viewport.plotter.render()
    return plotter_id, scene


def _run_screenshot(
    args: HeadlessArgs,
    settings: Settings,
    graph: Graph,
    saved: dict[int, ViewportCamera] | None = None,
) -> int:
    _plotter_id, scene = _render_target(args, graph, saved)
    transparent = str(settings.get("capture.transparent")) == "yes"
    out = args.screenshot
    assert out is not None
    scene.screenshot(out, scale=1, transparent_background=transparent)
    scene.close()
    print(f"PVA_DONE {out}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Export-scene mode
# ---------------------------------------------------------------------------


def _run_export_scene(
    args: HeadlessArgs,
    settings: Settings,
    graph: Graph,
    saved: dict[int, ViewportCamera] | None = None,
) -> int:
    plotter_id, scene = _render_target(args, graph, saved)
    out = args.export_scene
    assert out is not None
    node = scene.plotter_node
    viewport = scene.viewport
    try:
        export_scene(
            viewport.plotter,
            out,
            actors=viewport._actors,
            sun_actor=viewport._sun_actor,
            titles={nid: graph.node(nid).title for nid in viewport._actors},
            source=str(args.session),
            plotter_info={
                "id": plotter_id,
                "title": node.title,
                "frame": node.frame,
                "show_axes": bool(node.params["show_axes"].value),
            },
        )
    finally:
        scene.close()
    print(f"PVA_DONE {out}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _run_headless(args: HeadlessArgs) -> int:
    settings, settings_problem = load_user_settings()
    plotter_problem = load_plotter_theme()
    for problem in (settings_problem, plotter_problem):
        if problem is not None:
            print(problem, file=sys.stderr)
    pv.OFF_SCREEN = True

    doc = read_session_document(args.session)
    graph = graph_from_document(doc, source=args.session)
    saved = {
        vc.plotter_id: vc
        for vc in viewports_from_document(doc, graph, source=args.session)
    }
    if args.screenshot is not None:
        return _run_screenshot(args, settings, graph, saved)
    if args.export_scene is not None:
        return _run_export_scene(args, settings, graph, saved)
    return _run_animate(args, settings, graph, saved)


def run_headless(args: HeadlessArgs) -> int:
    """Run one headless invocation (screenshot, export-scene or animate) end to end.

    Every failure prints ``PVA_ERROR <message>`` to stdout and returns
    1 (:class:`~.base.errors.PvaError` and its subclasses
    ``ValidationError``/``SessionError``, plus ``OSError``); an
    unrecognized exception is a bug and propagates, its traceback
    landing on stderr as usual.  ``SIGTERM``/``SIGINT`` return 130,
    terminating any in-flight worker pool first.
    """
    old_sigterm = signal.signal(signal.SIGTERM, _raise_terminated)
    try:
        return _run_headless(args)
    except (KeyboardInterrupt, _Terminated):
        return 130
    except (PvaError, OSError) as exc:
        print(f"PVA_ERROR {exc}", flush=True)
        return 1
    finally:
        signal.signal(signal.SIGTERM, old_sigterm)
