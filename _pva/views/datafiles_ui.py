"""File ▸ Download All Assets…: the confirm dialog and Terminal progress.

:class:`DatafileDownloadUI` joins the File menu's entry to a
:class:`~_pva.controllers.datafiles_download.DatafileDownloader`.  The
confirm dialog (:func:`confirm_download`, a module-level seam) is the
only dialog; everything after it is Terminal lines with source
``"assets"``, written on the GUI thread only.  While a run is active
the menu entry reads "Cancel Asset Download" and a second request
cancels the download in flight.

Cancel interrupts the file in flight at its next downloaded chunk
(pooch writes to a temporary file and moves it into place only on
success, so no partial file is left under a real name).  Quitting the
app cancels a running download and waits briefly for it
(:meth:`DatafileDownloadUI.shutdown`).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QMessageBox, QWidget

from ..base.datafiles import (
    DOWNLOAD_ALL_SIZE_HINT,
    FetchAllResult,
    catalog,
    catalog_keys,
    data_directory,
)
from ..base.settings import get_settings
from ..controllers.datafiles_download import DatafileDownloader
from .menus import FileMenu

__all__ = ["DatafileDownloadUI", "confirm_download", "SOURCE"]

#: The Terminal source label for every line this module writes.
SOURCE = "assets"


def confirm_download(
    parent: QWidget | None, count: int, size_hint: str, directory: Path
) -> bool:
    """Ask whether to download ``count`` files (``size_hint`` in total)
    into ``directory``; the one dialog of the feature."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle("Download All Assets")
    box.setText(
        f"Download all {count} psi-data-utils sample files ({size_hint}) "
        f"into {directory}? Files already there are skipped."
    )
    download = box.addButton("Download", QMessageBox.ButtonRole.AcceptRole)
    box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
    box.exec()
    return box.clickedButton() is download


class DatafileDownloadUI(QObject):
    """Wires :class:`~_pva.views.menus.FileMenu`'s Download All Assets…
    entry to a background download and reports through ``log``.

    Parameters
    ----------
    parent : QObject
    menu : FileMenu
        Its entry's text follows the run state.
    log : callable
        ``log(source, message, ok=True)`` -- the window's Terminal sink.
    downloader : DatafileDownloader, optional
        Defaults to a real one; tests pass a fake.
    confirm : callable, optional
        ``confirm(parent, count, size_hint, directory) -> bool``;
        defaults to :func:`confirm_download` (looked up at call time).
    """

    def __init__(
        self,
        parent: QObject,
        menu: FileMenu,
        *,
        log: Callable[..., None],
        downloader: DatafileDownloader | None = None,
        confirm: Callable[..., bool] | None = None,
    ) -> None:
        super().__init__(parent)
        self._parent = parent
        self._menu = menu
        self._log = log
        self._confirm = confirm
        self.downloader = downloader if downloader is not None else DatafileDownloader()
        self.downloader.fileDone.connect(self._on_file_done)
        self.downloader.fileFailed.connect(self._on_file_failed)
        self.downloader.finished.connect(self._on_finished)
        self.downloader.failed.connect(self._on_failed)
        menu.downloadAssetsRequested.connect(self.request)

    def request(self) -> None:
        """Start the download after confirming, or cancel a run."""
        if self.downloader.running:
            self.downloader.cancel()
            self._log(SOURCE, "canceling the asset download")
            return
        problem = catalog().problem
        if problem is not None:
            self._log(SOURCE, f"asset download unavailable: {problem}", ok=False)
            return
        directory = data_directory(get_settings())
        count = len(catalog_keys())
        confirm = self._confirm if self._confirm is not None else confirm_download
        if not confirm(self._parent, count, DOWNLOAD_ALL_SIZE_HINT, directory):
            return
        self.downloader.start(directory)
        self._log(SOURCE, f"downloading {count} files into {directory}")
        self._menu.set_download_running(True)

    def shutdown(self) -> bool:
        """Cancel a running download and wait for its thread (wired to
        ``QApplication.aboutToQuit``); see :meth:`DatafileDownloader.
        shutdown`."""
        return self.downloader.shutdown()

    def _on_file_done(self, index: int, total: int, key: str, downloaded: bool) -> None:
        state = "downloaded" if downloaded else "cached"
        self._log(SOURCE, f"[{index}/{total}] {key} {state}")

    def _on_file_failed(self, index: int, total: int, key: str, message: str) -> None:
        self._log(SOURCE, f"[{index}/{total}] {key}: {message}", ok=False)

    def _on_finished(self, result: FetchAllResult) -> None:
        failed = len(result.failed)
        if result.canceled:
            done = len(result.downloaded) + len(result.cached) + failed
            text = f"asset download canceled after {done} of {result.total} files"
        else:
            text = (
                f"asset download complete: {len(result.downloaded)} downloaded, "
                f"{len(result.cached)} cached, {failed} failed"
            )
        self._log(SOURCE, text, ok=not failed)
        self._menu.set_download_running(False)

    def _on_failed(self, message: str) -> None:
        self._log(SOURCE, f"asset download failed: {message}", ok=False)
        self._menu.set_download_running(False)
