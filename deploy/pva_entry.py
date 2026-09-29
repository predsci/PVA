"""PyInstaller entry point for the PVA.app bundle.

Not part of the ``_pva`` package on purpose: mapflpy's ``TracerMP``
uses the ``multiprocessing`` *spawn* context, which in a frozen
(PyInstaller) app re-executes the bundle's main binary to launch each
child process. ``multiprocessing.freeze_support()`` must run before
anything else so that re-exec is recognized as a worker launch instead
of relaunching the whole GUI. Keeping this guard in a separate,
deploy-only module means ``_pva/run.py`` -- the source-tree entry
point, also used un-frozen -- never has to know about freezing.

Smoke-test mode (``PVA_SMOKE_TEST=1``): builds the real main window
(same construction path as normal startup, so missing data files or
hidden imports surface exactly as they would for a user) and exits
after 2s instead of running the event loop indefinitely, printing
``PVA_SMOKE_OK`` on success; before that, it also resolves and runs
the bundled ffmpeg binary, so a packaging regression there (a missing
binary, or a GPL build slipping in) fails the build the same way a
missing data file does. Added after a field failure: the earlier
"still alive after 8s" heuristic in deploy.sh's Smoke test phase was a
false positive -- matplotlib's first-run font-cache build alone can
take longer than 8s, so a genuine startup crash (missing asdf schema
data files) was never reached before the timeout. This mode gives the
Smoke test phase something deterministic to wait on instead.

The 2s callback closes the window (``window.close()``) rather than
calling ``app.exit(0)`` directly: ``PvaMainWindow.closeEvent`` is what
stops its evaluation worker ``QThread`` (``self.core.shutdown()``).
Exiting the app loop without going through that first destroys the
window -- and the still-running worker thread with it -- and Qt aborts
the process ("QThread: Destroyed while thread '' is still running").
"""

from __future__ import annotations

import multiprocessing
import os
import sys


def _run_smoke_test() -> int:
    """Build the real main window, assert it has data, then exit clean.

    Any exception is printed to stderr and reported as a failure (exit
    1) -- this is deliberately the same construction path as normal
    startup (``_pva.run.main``), just with a bounded lifetime, so it
    catches the same missing-import/missing-data-file failures a user
    would hit.
    """
    try:
        import re
        import subprocess
        from pathlib import Path

        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication

        from _pva.app import PvaMainWindow
        from _pva.base.animation import find_ffmpeg
        from _pva.base.project_templates import stock_project_templates
        from _pva.base.settings import Settings
        from _pva.base.templates import stock_groups
        from _pva.views.style import chrome_qss

        # The bundled ffmpeg (deploy/pva.spec) must be what find_ffmpeg()
        # resolves in a frozen app -- a fresh Settings() has a blank
        # capture.ffmpeg, so this is the same resolution order a real
        # render hits. -version must run clean and report the LGPL
        # build's own codec set, never a GPL one.
        ffmpeg = find_ffmpeg(Settings())
        meipass = Path(sys._MEIPASS)  # type: ignore[attr-defined]
        assert Path(ffmpeg).resolve().is_relative_to(meipass.resolve()), (
            f"find_ffmpeg() resolved {ffmpeg!r}, not the bundled binary under {meipass}"
        )
        version = subprocess.run(
            [ffmpeg, "-version"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert version.returncode == 0, f"{ffmpeg} -version failed: {version.stderr}"
        assert "--enable-gpl" not in version.stdout, (
            f"{ffmpeg} reports a GPL build: {version.stdout}"
        )
        assert "--enable-libopenh264" in version.stdout, (
            f"{ffmpeg} was not built with libopenh264: {version.stdout}"
        )
        print(f"PVA_SMOKE_FFMPEG {ffmpeg}")

        app = QApplication(sys.argv)
        window = PvaMainWindow()

        groups = stock_groups()
        assert not groups.is_empty, f"stock_groups() returned {groups!r}"

        templates = stock_project_templates()
        assert not templates.is_empty, (
            f"stock_project_templates() returned {templates!r}"
        )

        # The shipped chrome.qss asset must have been collected into the
        # bundle and rendered clean -- a missing/broken asset degrades
        # to the fallback stylesheet silently (chrome_qss() never
        # raises), so this is the only place a packaging regression
        # (the asset not making it into the frozen app) would surface.
        qss = chrome_qss()
        assert qss, "chrome_qss() returned empty"
        assert not re.search(r"@[a-z_]+", qss), (
            f"chrome_qss() left unresolved tokens: {qss!r}"
        )

        def _quit() -> None:
            # window.close() runs PvaMainWindow.closeEvent, which stops
            # the evaluation worker thread cleanly before the app loop
            # exits -- see the module docstring.
            window.close()
            app.exit(0)

        QTimer.singleShot(2000, _quit)
        exit_code = app.exec()
    except Exception:
        import traceback

        traceback.print_exc(file=sys.stderr)
        return 1

    if exit_code != 0:
        return exit_code

    print("PVA_SMOKE_OK")
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()

    if os.environ.get("PVA_SMOKE_TEST") == "1":
        raise SystemExit(_run_smoke_test())

    from _pva.run import main

    raise SystemExit(main())
