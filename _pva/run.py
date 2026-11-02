"""Entry point: ``python -m _pva.run`` (or ``python _pva/run.py``).

Builds the ``QApplication``, chrome, and app icon (all pyvista-free and
cheap), shows :class:`~_pva.views.splash.PvaSplash` immediately, imports
the heavy ``_pva.app`` chain (pyvista/VTK/astropy) in a background
thread while the splash animates, then assembles
:class:`~_pva.app.PvaMainWindow` (which starts the evaluation worker
thread on show) and runs the event loop.  A ``.pyv``/HDF path handed to
the app at launch -- a Finder/Explorer double-click (delivered as a
``QFileOpenEvent``, macOS) or a plain argv path -- is opened once the
window exists (:class:`PvaApplication`, :func:`launch_paths`,
:mod:`~_pva.views.launch`).

Deliberately imports nothing from ``_pva.views`` beyond ``style`` /
``branding`` / ``splash`` / ``launch`` (all pyvista-free) at module
level -- and never ``_pva.app`` itself -- so a plain ``import _pva.run``
stays cheap; the heavy import happens only inside :func:`main`, via
:func:`import_in_background`.

A ``--headless`` argv (:mod:`~_pva.cli`, stdlib-only and imported at
module level -- cheap either way) skips the GUI entirely: :func:`main`
routes straight to :func:`~_pva.headless.run_headless` (imported lazily,
only once ``--headless`` is confirmed present) and returns its exit
code, never constructing a ``QApplication`` or importing ``_pva.app``.
"""

from __future__ import annotations

import importlib
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QEvent, QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

if __package__ in (None, ""):  # run as a script (``python _pva/run.py``)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _pva.cli import parse_headless, print_version_if_requested  # noqa: E402
from _pva.views.branding import APP_NAME, app_icon, app_version  # noqa: E402
from _pva.views.launch import LaunchOpener  # noqa: E402
from _pva.views.splash import PvaSplash  # noqa: E402
from _pva.views.style import (  # noqa: E402
    APP,
    apply_chrome,
    load_stylesheet,
    write_default_stylesheet,
)

if TYPE_CHECKING:
    from types import ModuleType

__all__ = [
    "main",
    "import_in_background",
    "PvaApplication",
    "launch_paths",
    "defer_launch_opens",
]


class PvaApplication(QApplication):
    """``QApplication`` subclass that catches ``QFileOpenEvent``
    (macOS Finder double-click / Open With -- delivered as an event,
    never argv) and routes it to the attached :class:`~_pva.views.
    launch.LaunchOpener`, the same entry an argv path uses
    (:meth:`queue_open`).

    macOS can deliver the ``FileOpen`` event during the splash's local
    event loop, before the main window (and so the opener) exists --
    :meth:`event` buffers any path that arrives before
    :meth:`attach_opener`, which drains them in order once attached.
    """

    def __init__(self, argv: list[str]) -> None:
        super().__init__(argv)
        self._opener: Callable[[str], None] | None = None
        self._pending: list[str] = []

    def attach_opener(self, opener: Callable[[str], None]) -> None:
        """Attach ``opener`` and immediately drain every path buffered
        before now, in the order they arrived."""
        self._opener = opener
        pending, self._pending = self._pending, []
        for path in pending:
            opener(path)

    def queue_open(self, path: str) -> None:
        """Open ``path`` now if an opener is attached, else buffer it
        -- the same entry :meth:`event` uses for a ``QFileOpenEvent``
        and :func:`main` uses for argv paths."""
        if self._opener is not None:
            self._opener(path)
        else:
            self._pending.append(path)

    def event(self, event: QEvent) -> bool:  # noqa: N802 (Qt API)
        if event.type() == QEvent.Type.FileOpen:
            self.queue_open(event.file())  # type: ignore[attr-defined]
            return True
        return super().event(event)


def launch_paths(argv: list[str]) -> list[str]:
    """The argv entries worth opening at launch, in order: drops
    anything starting with ``-`` (a flag, or macOS's stray
    ``-psn_0_...`` process-serial argument) and anything that does not
    exist on disk -- everything else is assumed to be a file the user
    meant to open."""
    return [arg for arg in argv if not arg.startswith("-") and Path(arg).exists()]


def defer_launch_opens(app: PvaApplication, window: Any) -> None:
    """Attach the :class:`~_pva.views.launch.LaunchOpener` (draining
    every buffered launch path) once ``window`` has been shown and its
    evaluation worker started: registered on the window's
    ``on_first_shown`` callbacks and run from the event loop, never
    inside ``showEvent`` itself."""
    opener = LaunchOpener(window).open_path
    window.on_first_shown.append(
        lambda: QTimer.singleShot(0, lambda: app.attach_opener(opener))
    )


def import_in_background(name: str, splash: PvaSplash) -> ModuleType:
    """Import ``name`` off the GUI thread while ``splash`` keeps
    animating on it.

    Runs ``importlib.import_module(name)`` in a daemon
    :class:`threading.Thread`; the GUI thread spins a local
    :class:`~PySide6.QtCore.QEventLoop`, quit by a
    :class:`~PySide6.QtCore.QTimer` polling ``thread.is_alive()`` every
    ``APP["splash_tick_ms"]`` (the same period ``splash``'s own dot
    animation ticks at, so both keep moving throughout the import).
    Only the import itself runs off-thread -- no ``QObject`` is
    constructed there. Any exception raised during the import is
    captured and re-raised here, on the caller's (GUI) thread, once the
    loop exits -- a broken install still surfaces its traceback instead
    of hanging silently.
    """
    outcome: dict[str, object] = {}

    def _target() -> None:
        try:
            outcome["module"] = importlib.import_module(name)
        except BaseException as exc:  # noqa: BLE001 -- re-raised below
            outcome["exc"] = exc

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()

    if thread.is_alive():
        loop = QEventLoop()
        timer = QTimer()

        def _poll() -> None:
            if not thread.is_alive():
                loop.quit()

        timer.timeout.connect(_poll)
        timer.start(int(APP["splash_tick_ms"]))
        loop.exec()
        timer.stop()
    thread.join()

    exc = outcome.get("exc")
    if exc is not None:
        raise exc  # type: ignore[misc]  # the thread's own captured exception
    return outcome["module"]  # type: ignore[return-value]


def main() -> int:
    """Run the application; returns the event loop's exit code.

    A ``--headless`` argv (:func:`~_pva.cli.parse_headless`) skips the
    GUI entirely -- no ``QApplication``, no splash, no window -- and
    runs :func:`~_pva.headless.run_headless` instead, returning its
    exit code directly.  ``--version`` prints the version and copyright
    line and returns 0 before the headless check.
    """
    if print_version_if_requested(sys.argv[1:]):
        return 0
    headless = parse_headless(sys.argv[1:])
    if headless is not None:
        from _pva.headless import run_headless

        return run_headless(headless)

    app = PvaApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(app_version())
    # Cheap and pyvista-free: seed/load the user stylesheet and apply
    # the chrome before any widget (including the splash) is built.
    write_default_stylesheet()
    load_stylesheet()
    apply_chrome(app)
    app.setWindowIcon(app_icon())

    splash = PvaSplash()
    splash.start()
    module = import_in_background("_pva.app", splash)
    window = module.PvaMainWindow(show=False, stage_hook=splash.tick)
    # Paths (argv, and any FileOpen event delivered during the splash's
    # local event loop) stay buffered by PvaApplication until the
    # window's first show, so the opening pass runs on the worker with
    # the canvas animating instead of synchronously before the show.
    for path in launch_paths(sys.argv[1:]):
        app.queue_open(path)
    defer_launch_opens(app, window)
    splash.hold_then_finish(window)  # holds, shows the window, hands off
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
