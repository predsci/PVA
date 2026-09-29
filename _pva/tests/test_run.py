"""Tests for ``_pva/run.py``: the module-import cheapness pin
(``import _pva.run`` must stay pyvista/``_pva.app``-free),
``import_in_background``, ``PvaApplication`` (launch-time
``QFileOpenEvent``/argv plumbing), and ``launch_paths``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_run_module_import_leaves_app_and_pyvista_out_of_sys_modules():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import _pva.run\n"
            "assert 'pyvista' not in sys.modules, sorted(sys.modules)\n"
            "assert '_pva.app' not in sys.modules, sorted(sys.modules)\n",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


class TestImportInBackground:
    def test_returns_the_imported_module(self, offscreen_qapp):
        import json

        from _pva.run import import_in_background
        from _pva.views.splash import PvaSplash

        splash = PvaSplash()
        module = import_in_background("json", splash)
        assert module is json

    def test_raising_import_reraises_on_the_callers_thread(self, offscreen_qapp):
        from _pva.run import import_in_background
        from _pva.views.splash import PvaSplash

        splash = PvaSplash()
        with pytest.raises(RuntimeError, match="deliberate import-time failure"):
            import_in_background("_pva.tests._raises_on_import", splash)


# ---------------------------------------------------------------------------
# PvaApplication
# ---------------------------------------------------------------------------
#
# A subprocess, like the import-hygiene test above: QApplication is a
# process-wide singleton, and by the time this module's tests run
# in-process most other test files' ``offscreen_qapp`` fixture has
# already constructed a plain ``QApplication`` -- a second
# ``PvaApplication(...)`` construction would raise. Each subprocess
# gets a clean slate instead.


def _run_pva_application_script(body: str) -> subprocess.CompletedProcess[str]:
    script = (
        "import sys\n"
        "from PySide6.QtGui import QFileOpenEvent\n"
        "from PySide6.QtCore import QEvent\n"
        "from _pva.run import PvaApplication\n"
        "app = PvaApplication([])\n"
        f"{body}\n"
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


class TestPvaApplication:
    def test_buffers_a_file_open_delivered_before_attach_and_drains_on_attach(self):
        result = _run_pva_application_script(
            "received = []\n"
            "app.event(QFileOpenEvent('/tmp/before.pyv'))\n"
            "assert received == [], received\n"
            "app.attach_opener(received.append)\n"
            "assert received == ['/tmp/before.pyv'], received\n"
            "print('OK')\n"
        )
        assert result.returncode == 0, result.stderr
        assert "OK" in result.stdout

    def test_dispatches_directly_once_attached(self):
        result = _run_pva_application_script(
            "received = []\n"
            "app.attach_opener(received.append)\n"
            "assert received == [], received\n"
            "app.event(QFileOpenEvent('/tmp/after.pyv'))\n"
            "assert received == ['/tmp/after.pyv'], received\n"
            "print('OK')\n"
        )
        assert result.returncode == 0, result.stderr
        assert "OK" in result.stdout

    def test_event_returns_true_for_file_open_and_delegates_otherwise(self):
        # Qt fact (probed empirically, PySide6 6.11.1): the base
        # QApplication.event()'s default handling returns True for
        # QEvent.Type.User (and Timer) -- not False -- so QEvent.Type.
        # Move (an ordinary, clearly-not-FileOpen event no QApplication
        # specially handles) is used here instead to exercise the
        # "delegates to super().event()" half.
        result = _run_pva_application_script(
            "app.attach_opener(lambda p: None)\n"
            "handled = app.event(QFileOpenEvent('/tmp/x.pyv'))\n"
            "assert handled is True, handled\n"
            "assert app.event(QEvent(QEvent.Type.Move)) is False\n"
            "print('OK')\n"
        )
        assert result.returncode == 0, result.stderr
        assert "OK" in result.stdout

    def test_queue_open_is_the_same_entry_as_the_file_open_event(self):
        result = _run_pva_application_script(
            "received = []\n"
            "app.queue_open('/tmp/queued.pyv')\n"
            "assert received == [], received\n"
            "app.attach_opener(received.append)\n"
            "assert received == ['/tmp/queued.pyv'], received\n"
            "print('OK')\n"
        )
        assert result.returncode == 0, result.stderr
        assert "OK" in result.stdout

    def test_multiple_buffered_paths_drain_in_order(self):
        result = _run_pva_application_script(
            "received = []\n"
            "app.event(QFileOpenEvent('/tmp/one.pyv'))\n"
            "app.event(QFileOpenEvent('/tmp/two.pyv'))\n"
            "app.attach_opener(received.append)\n"
            "assert received == ['/tmp/one.pyv', '/tmp/two.pyv'], received\n"
            "print('OK')\n"
        )
        assert result.returncode == 0, result.stderr
        assert "OK" in result.stdout


# ---------------------------------------------------------------------------
# launch_paths
# ---------------------------------------------------------------------------


class TestLaunchPaths:
    def test_keeps_existing_files_in_order(self, tmp_path: Path) -> None:
        from _pva.run import launch_paths

        a = tmp_path / "a.pyv"
        b = tmp_path / "b.h5"
        a.write_text("x")
        b.write_text("x")
        assert launch_paths([str(a), str(b)]) == [str(a), str(b)]

    def test_drops_flags(self, tmp_path: Path) -> None:
        from _pva.run import launch_paths

        a = tmp_path / "a.pyv"
        a.write_text("x")
        assert launch_paths(["--some-flag", str(a)]) == [str(a)]

    def test_drops_macos_psn_argument(self, tmp_path: Path) -> None:
        from _pva.run import launch_paths

        a = tmp_path / "a.pyv"
        a.write_text("x")
        assert launch_paths(["-psn_0_1", str(a)]) == [str(a)]

    def test_drops_nonexistent_paths(self, tmp_path: Path) -> None:
        from _pva.run import launch_paths

        missing = tmp_path / "missing.pyv"
        assert launch_paths([str(missing)]) == []

    def test_empty_argv(self) -> None:
        from _pva.run import launch_paths

        assert launch_paths([]) == []
