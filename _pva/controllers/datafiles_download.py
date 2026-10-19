"""The background "download every sample file" job.

:class:`DatafileDownloader` hosts :func:`~_pva.base.datafiles.
fetch_all_datafiles` on its own ``QThread`` (the
:class:`~_pva.controllers.worker.EvaluationWorker` pattern: the object
is moved onto the thread and every signal crosses back to the GUI
thread as a queued connection).  The thread exists only while a run is
active: :meth:`DatafileDownloader.start` creates it and the run's end
quits and joins it, so a later :meth:`~DatafileDownloader.start` makes
a fresh one.

Cancellation interrupts the file in flight at its next downloaded
chunk (the fetch polls the cancel event), leaving no partial file
under a real name.  :meth:`DatafileDownloader.shutdown` is the quit
path: it cancels and waits briefly for the thread, so the process
never exits with a running ``QThread``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal, Slot

from ..base.datafiles import DataFilesError, FetchAllResult, fetch_all_datafiles
from ..utils.typing import PathLike

__all__ = ["DatafileDownloader"]


class _Joiner(QObject):
    """Lives on the GUI thread: joins a finished run's thread there,
    so no thread is ever joined from itself."""

    @Slot(object)
    def join(self, thread: QThread) -> None:
        if thread.isFinished():
            return
        thread.quit()
        thread.wait()


#: How long the quit path waits for a run to wind down: pooch bounds
#: every request read at 30 s, plus a margin.
SHUTDOWN_TIMEOUT_MS = 35_000


class DatafileDownloader(QObject):
    """Runs one download-everything job at a time on a worker thread.

    The object moves onto a fresh ``QThread`` for the run and back to
    the GUI thread as the run ends, where the thread is joined.

    Parameters
    ----------
    fetch : callable, optional
        Replaces :func:`~_pva.base.datafiles.fetch_all_datafiles`
        (same keyword signature); the test seam.
    parent : QObject, optional

    Signals
    -------
    fileDone(int, int, str, bool)
        ``(index, total, key, downloaded)`` -- one file fetched;
        ``downloaded`` is ``False`` for a cache hit.
    fileFailed(int, int, str, str)
        ``(index, total, key, message)`` -- one file failed.
    finished(object)
        The run's :class:`~_pva.base.datafiles.FetchAllResult`.
    failed(str)
        The run failed: the catalog was unavailable, or an unexpected
        error escaped the fetch.
    """

    fileDone = Signal(int, int, str, bool)
    fileFailed = Signal(int, int, str, str)
    finished = Signal(object)
    failed = Signal(str)
    _begin = Signal(object)
    _joinRequested = Signal(object)

    def __init__(
        self,
        fetch: Callable[..., FetchAllResult] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._fetch = fetch if fetch is not None else fetch_all_datafiles
        self._cancel = threading.Event()
        self._thread: QThread | None = None
        self._running = False
        self._home = QThread.currentThread()
        self._joiner = _Joiner()
        self._begin.connect(self._run)
        self._joinRequested.connect(self._joiner.join)

    @property
    def running(self) -> bool:
        """True from :meth:`start` until the run ends."""
        return self._running

    def start(self, directory: PathLike) -> None:
        """Begin a run into ``directory``; a no-op while one is active."""
        if self._running:
            return
        self._running = True
        self._cancel.clear()
        if self._thread is not None:
            self._joiner.join(self._thread)
        self._home = QThread.currentThread()
        self._thread = QThread()
        self.moveToThread(self._thread)
        self._thread.start()
        self._begin.emit(Path(directory))

    def cancel(self) -> None:
        """Stop the run, interrupting the file in flight at its next
        chunk."""
        self._cancel.set()

    def shutdown(self, timeout_ms: int = SHUTDOWN_TIMEOUT_MS) -> bool:
        """Cancel any run and wait for its thread (the quit path).

        Returns ``True`` when no thread is left running, ``False`` when
        it was still running after ``timeout_ms``.  The default covers
        pooch's own per-request timeout (30 s): a read stalled on a dead
        socket fails on its own inside that window and the thread ends
        cleanly, which is why the thread is never terminated -- a
        terminated thread still crashes the process on exit.  Safe to
        call when idle.  Connect it through a plain callable or a
        GUI-thread object (as ``DatafileDownloadUI.shutdown`` does):
        mid-run this object lives on the worker thread, so a direct
        slot connection would queue there instead of running.
        """
        self._cancel.set()
        thread = self._thread
        if thread is None:
            return True
        thread.quit()
        return bool(thread.wait(timeout_ms))

    @Slot(object)
    def _run(self, directory: Path) -> None:
        """Worker-thread body: fetch everything, then report."""
        try:
            result = self._fetch(
                directory,
                on_file=self._on_file,
                should_cancel=self._cancel.is_set,
            )
        except Exception as exc:  # noqa: BLE001 -- never wedge the UI
            self._end(None, str(exc))
        else:
            self._end(result, None)

    def _on_file(self, index, total, key, result, error) -> None:
        if error is not None:
            self.fileFailed.emit(index, total, key, error)
        else:
            self.fileDone.emit(index, total, key, bool(result.downloaded))

    def _end(self, result: FetchAllResult | None, problem: str | None) -> None:
        """Hand the object back to the GUI thread, report the outcome
        there, and have the GUI side join the worker thread."""
        thread = self._thread
        self.moveToThread(self._home)
        self._running = False
        if problem is not None:
            self.failed.emit(problem)
        else:
            self.finished.emit(result)
        self._joinRequested.emit(thread)
