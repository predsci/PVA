"""Headless-mode command line: ``--headless``/``--screenshot``/``--animate``/
``--export-scene`` (plus ``--zoom``) argument parsing, the frozen/dev re-entry
command, and the child process's stdout progress protocol (SCHEMA,
"Headless mode").

Stdlib only (no PySide6, no pyvista) so ``_pva/run.py`` can import this
module at the very top of ``main()``, before the GUI import chain, and so
a plain ``import _pva.cli`` stays cheap for anything that only needs the
argument model (the Animate editor, launching a render subprocess).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import _pva

__all__ = [
    "version_line",
    "print_version_if_requested",
    "HeadlessArgs",
    "parse_headless",
    "headless_command",
    "parse_progress_line",
]


def version_line() -> str:
    """The one-line ``--version`` output: version, copyright, license."""
    return f"PVA {_pva.__version__} — {_pva.__copyright__} — Apache 2.0 license"


def print_version_if_requested(argv: list[str]) -> bool:
    """Print :func:`version_line` and return ``True`` when ``argv``
    (``sys.argv[1:]``) contains ``--version``; ``False`` otherwise.
    The GUI entry point exits before building any Qt object."""
    if "--version" not in argv:
        return False
    print(version_line())
    return True


@dataclass(slots=True)
class HeadlessArgs:
    """One parsed ``--headless`` invocation.

    Parameters
    ----------
    session : Path
        The ``.pyv`` file to load.
    screenshot : Path or None
        Screenshot-mode output path; ``None`` in the other modes.
    animate : str or None
        Animate-mode target: a saved animation's name, a blank string
        (``--animate`` with no value -- the session's only animation),
        or a path to a YAML spec file; ``None`` in the other modes.
        Exactly one of :attr:`screenshot`/:attr:`animate`/
        :attr:`export_scene` is set (enforced by
        :func:`parse_headless`'s argument parser).
    out : Path or None
        Animate-mode movie output path override; ``None`` defers to
        the animation's own ``output`` (or, blank, the resolved
        capture directory).
    plotter : int or None
        The target Plotter node's id; ``None`` means the graph's main
        Plotter.
    size : (int, int) or None
        A ``--size WxH`` override; ``None`` defers to the animation's
        own width/height (animate mode) or the 1280x720 default
        (screenshot mode).
    jobs : int
        Worker process count for animate mode; ``0`` means auto (half
        the machine's CPU count, or the ``capture.jobs`` setting).
        Either way, the count is a ceiling only -- the render always
        measures the first frame's memory footprint and caps the
        worker count against available memory.
    frames_dir : Path or None
        Animate-mode frame directory override; ``None`` uses the
        kept-frames sibling folder or a temporary directory.
    keep_frames : bool
        Keep the rendered PNG frame sequence after assembly.
    frames_only : bool
        Render the PNG frame sequence only: no ffmpeg, frames kept.
    export_scene : Path or None
        Export-scene-mode glTF output path (a ``.scene.json`` sidecar
        is written beside it); ``None`` in the other modes.
    zoom : float
        Camera zoom factor applied after the scene's camera fit in
        screenshot and export-scene modes; always positive.
    """

    session: Path
    screenshot: Path | None
    animate: str | None
    out: Path | None
    plotter: int | None
    size: tuple[int, int] | None
    jobs: int
    frames_dir: Path | None
    keep_frames: bool
    frames_only: bool = False
    export_scene: Path | None = None
    zoom: float = 1.0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pva --headless",
        description=(
            "Render a .pyv session's Plotter scene off-screen: a PNG "
            "(--screenshot), a movie (--animate) or a glTF scene with a "
            "styling sidecar (--export-scene)."
        ),
    )
    parser.add_argument("--version", action="version", version=version_line())
    parser.add_argument("--headless", required=True, type=Path, metavar="SESSION")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--screenshot", type=Path, default=None, metavar="OUT.png")
    mode.add_argument(
        "--animate",
        nargs="?",
        const="",
        default=None,
        metavar="NAME_OR_YAML",
    )
    mode.add_argument(
        "--export-scene",
        dest="export_scene",
        type=Path,
        default=None,
        metavar="OUT.gltf",
    )
    parser.add_argument("--zoom", type=float, default=1.0, metavar="F")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--plotter", type=int, default=None)
    parser.add_argument("--size", type=str, default=None, metavar="WxH")
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--frames-dir", dest="frames_dir", type=Path, default=None)
    parser.add_argument("--keep-frames", dest="keep_frames", action="store_true")
    parser.add_argument("--frames-only", dest="frames_only", action="store_true")
    # Hidden flag; PVA_SONIFICATION=1 is the environment equivalent.
    parser.add_argument(
        "--sonification", action="store_true", help=argparse.SUPPRESS
    )
    return parser


def _parse_size(
    parser: argparse.ArgumentParser, raw: str | None
) -> tuple[int, int] | None:
    if raw is None:
        return None
    width_str, _, height_str = raw.partition("x")
    try:
        width, height = int(width_str), int(height_str)
    except ValueError:
        parser.error(f"--size must be WxH (e.g. 1280x720); got {raw!r}")
    if width <= 0 or height <= 0:
        parser.error(f"--size dimensions must be positive; got {raw!r}")
    return width, height


def parse_headless(argv: list[str]) -> HeadlessArgs | None:
    """Parse ``argv`` (``sys.argv[1:]``) as a headless invocation.

    Returns
    -------
    HeadlessArgs or None
        ``None`` when ``--headless`` is not present anywhere in
        ``argv`` -- the ordinary GUI launch path (``_pva.run.main``)
        proceeds untouched, and a bare file path in ``argv`` still
        reaches ``launch_paths`` exactly as before.

    Raises
    ------
    SystemExit
        With code 2 (argparse's own convention) on any malformed
        ``--headless`` invocation once ``--headless`` itself is
        present -- not exactly one of ``--screenshot``/``--animate``/
        ``--export-scene``, a non-positive ``--zoom``, an unparsable
        ``--size``, or any other argparse-level error; the message goes
        to stderr.
    """
    if not any(arg == "--headless" or arg.startswith("--headless=") for arg in argv):
        return None
    parser = _build_parser()
    ns = parser.parse_args(argv)
    size = _parse_size(parser, ns.size)
    if not ns.zoom > 0.0:
        parser.error(f"--zoom must be positive; got {ns.zoom!r}")
    return HeadlessArgs(
        session=ns.headless,
        screenshot=ns.screenshot,
        animate=ns.animate,
        out=ns.out,
        plotter=ns.plotter,
        size=size,
        jobs=ns.jobs,
        frames_dir=ns.frames_dir,
        keep_frames=ns.keep_frames,
        frames_only=ns.frames_only,
        export_scene=ns.export_scene,
        zoom=ns.zoom,
    )


def headless_command() -> list[str]:
    """The base command a caller (the Animate editor's render launch)
    appends ``--headless ...`` arguments to.

    ``[sys.executable]`` when running from a frozen PyInstaller bundle
    (``sys.executable`` is the app's own bundled binary, which
    re-enters ``deploy/pva_entry.py`` -> ``_pva.run.main`` on any
    argv); otherwise ``[sys.executable, "-m", "_pva.run"]`` (a plain
    dev-environment interpreter).
    """
    if getattr(sys, "frozen", False):
        return [sys.executable]
    return [sys.executable, "-m", "_pva.run"]


#: The five progress-line prefixes a headless child process prints to
#: stdout, one per line -- the parent (``AnimateController``) never
#: parses anything else off that stream.
_PROGRESS_PREFIXES = (
    "PVA_PROGRESS",
    "PVA_JOBS",
    "PVA_FRAMES",
    "PVA_DONE",
    "PVA_ERROR",
)


def parse_progress_line(line: str) -> tuple[str, ...] | None:
    """Parse one line of the headless child's stdout progress protocol.

    ``"PVA_PROGRESS <done> <total>"`` -> ``("PVA_PROGRESS", done,
    total)``; ``"PVA_JOBS <jobs> <footprint_mb> <available_mb>"`` ->
    ``("PVA_JOBS", jobs, footprint_mb, available_mb)`` (an animate
    render's worker-count decision, printed once before any worker
    starts); ``"PVA_FRAMES <dir>"`` -> ``("PVA_FRAMES", dir)`` (where kept
    frames went); ``"PVA_DONE <path>"`` -> ``("PVA_DONE", path)``;
    ``"PVA_ERROR <message>"`` -> ``("PVA_ERROR", message)`` (the
    message is everything after the prefix, spaces included).
    ``None`` for a blank line, a line with an unrecognized prefix, or a
    malformed ``PVA_PROGRESS``/``PVA_JOBS`` line (not exactly the
    expected field count).
    """
    line = line.rstrip("\n").rstrip("\r")
    if not line:
        return None
    prefix, sep, rest = line.partition(" ")
    if not sep or prefix not in _PROGRESS_PREFIXES:
        return None
    if prefix == "PVA_PROGRESS":
        parts = rest.split()
        if len(parts) != 2:
            return None
        return (prefix, *parts)
    if prefix == "PVA_JOBS":
        parts = rest.split()
        if len(parts) != 3:
            return None
        return (prefix, *parts)
    return (prefix, rest)
