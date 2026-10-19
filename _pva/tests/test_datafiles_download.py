"""Tests for controllers/datafiles_download.py: the background job.

The fetch loop is replaced by a fake through the ``fetch=`` seam, so no
network or psi-data-utils file is touched.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QObject, QThread, Slot
from PySide6.QtWidgets import QApplication

from _pva.base.datafiles import DataFilesError, FetchAllResult, FetchResult
from _pva.controllers.datafiles_download import DatafileDownloader

pytestmark = pytest.mark.gui


def _wait(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting for the downloader")
        QApplication.processEvents()
        time.sleep(0.005)


class _Sink(QObject):
    """A GUI-thread receiver, so queued delivery is observable."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list = []

    @Slot(int, int, str, bool)
    def done(self, *a) -> None:
        self.events.append(("done", a, QThread.currentThread()))

    @Slot(int, int, str, str)
    def failed(self, *a) -> None:
        self.events.append(("failed", a, QThread.currentThread()))

    @Slot(object)
    def finished(self, r) -> None:
        self.events.append(("finished", r, QThread.currentThread()))


def _fake(threads: list, observed: list):
    def fetch(directory, *, on_file, should_cancel):
        threads.append(QThread.currentThread())
        observed.append(Path(directory))
        on_file(1, 2, "a.h5", FetchResult(Path("a"), True), None)
        on_file(2, 2, "b.h5", None, "download failed for b.h5: boom")
        return FetchAllResult(("a.h5",), (), (("b.h5", "boom"),), False, 2)

    return fetch


def test_start_emits_in_order_and_finishes_on_gui_thread(qapp, tmp_path):
    threads: list = []
    observed: list = []
    downloader = DatafileDownloader(fetch=_fake(threads, observed))
    sink = _Sink()
    events = sink.events
    gui = QThread.currentThread()
    downloader.fileDone.connect(sink.done)
    downloader.fileFailed.connect(sink.failed)
    downloader.finished.connect(sink.finished)

    assert not downloader.running
    downloader.start(tmp_path)
    assert downloader.running
    _wait(lambda: len(events) == 3)

    assert [e[0] for e in events] == ["done", "failed", "finished"]
    assert events[0][1] == (1, 2, "a.h5", True)
    assert events[1][1] == (2, 2, "b.h5", "download failed for b.h5: boom")
    assert events[2][1].failed == (("b.h5", "boom"),)
    assert all(e[2] is gui for e in events)
    assert threads[0] is not gui
    assert observed == [tmp_path]
    _wait(lambda: not downloader.running)


def test_cancel_sets_the_event_the_fetch_observes(qapp, tmp_path):
    gate = threading.Event()
    seen: list[bool] = []

    def fetch(directory, *, on_file, should_cancel):
        gate.wait(5)
        seen.append(should_cancel())
        return FetchAllResult((), (), (), True, 3)

    downloader = DatafileDownloader(fetch=fetch)
    results: list = []
    downloader.finished.connect(results.append)
    downloader.start(tmp_path)
    downloader.cancel()
    gate.set()
    _wait(lambda: results)
    assert seen == [True]
    assert results[0].canceled is True


def test_second_start_after_finish_makes_a_fresh_run(qapp, tmp_path):
    threads: list = []
    downloader = DatafileDownloader(fetch=_fake(threads, []))
    finished: list = []
    downloader.finished.connect(finished.append)
    for expected in (1, 2):
        downloader.start(tmp_path)
        _wait(lambda: len(finished) == expected)
        _wait(lambda: not downloader.running)
    assert len(threads) == 2


def test_catalog_problem_emits_failed(qapp, tmp_path):
    def fetch(directory, *, on_file, should_cancel):
        raise DataFilesError("registry gone")

    downloader = DatafileDownloader(fetch=fetch)
    problems: list[str] = []
    downloader.failed.connect(problems.append)
    downloader.start(tmp_path)
    _wait(lambda: problems)
    assert problems == ["registry gone"]
    _wait(lambda: not downloader.running)


def _slow_fetch(directory, *, on_file, should_cancel):
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if should_cancel():
            return FetchAllResult((), (), (), True, 1)
        time.sleep(0.01)
    return FetchAllResult((), (), (), False, 1)


def test_shutdown_mid_run_cancels_and_joins(qapp, tmp_path):
    downloader = DatafileDownloader(fetch=_slow_fetch)
    downloader.start(tmp_path)
    time.sleep(0.05)
    thread = downloader._thread
    began = time.monotonic()
    assert downloader.shutdown() is True
    assert time.monotonic() - began < 1.0
    assert thread.isFinished()
    _wait(lambda: not downloader.running)


def test_shutdown_idle_is_a_noop(qapp):
    downloader = DatafileDownloader(fetch=_slow_fetch)
    assert downloader.shutdown() is True
    assert not downloader.running


def test_unexpected_exception_routes_to_failed(qapp, tmp_path):
    def fetch(directory, *, on_file, should_cancel):
        raise RuntimeError("kaboom")

    downloader = DatafileDownloader(fetch=fetch)
    problems: list[str] = []
    downloader.failed.connect(problems.append)
    downloader.start(tmp_path)
    _wait(lambda: problems)
    assert problems == ["kaboom"]
    _wait(lambda: not downloader.running)


def test_quit_mid_download_exits_cleanly(tmp_path):
    script = textwrap.dedent(
        """
        import sys, time
        from PySide6.QtCore import QCoreApplication, QTimer
        from _pva.base.datafiles import FetchAllResult
        from _pva.controllers.datafiles_download import DatafileDownloader

        def fetch(directory, *, on_file, should_cancel):
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if should_cancel():
                    return FetchAllResult((), (), (), True, 1)
                time.sleep(0.01)
            return FetchAllResult((), (), (), False, 1)

        began = time.monotonic()
        app = QCoreApplication([])
        downloader = DatafileDownloader(fetch=fetch)
        # A plain callable runs directly: the downloader itself lives on its
        # worker thread mid-run, so a bound-method connection would queue there.
        app.aboutToQuit.connect(lambda: downloader.shutdown())
        downloader.start(%r)
        QTimer.singleShot(200, app.quit)
        code = app.exec()
        print("RUN_SECONDS", time.monotonic() - began)
        sys.exit(code)
        """
    ) % str(tmp_path)
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30
    )
    elapsed = float(proc.stdout.split("RUN_SECONDS")[-1])
    assert proc.returncode == 0, proc.stderr
    assert "Destroyed while thread" not in proc.stderr
    assert elapsed < 2.0
