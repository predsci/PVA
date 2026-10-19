"""Tests for views/datafiles_ui.py: confirm seam, Terminal lines, menu text.

Offscreen and dialog-free: the confirm seam is injected and the
downloader is a fake, so nothing downloads.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from _pva.base import datafiles
from _pva.base.datafiles import FetchAllResult
from _pva.views.datafiles_ui import DatafileDownloadUI
from _pva.views.menus import FileMenu


class FakeDownloader(QObject):
    fileDone = Signal(int, int, str, bool)
    fileFailed = Signal(int, int, str, str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.running = False
        self.started: list[Path] = []
        self.canceled = 0

    def start(self, directory) -> None:
        self.started.append(Path(directory))
        self.running = True

    def cancel(self) -> None:
        self.canceled += 1


@pytest.fixture()
def rig(offscreen_qapp, monkeypatch, tmp_path):
    monkeypatch.setattr(datafiles, "registry_keys", lambda: ("example_datafiles/a.h5",))
    datafiles.reset_catalog()
    monkeypatch.setattr(
        "_pva.views.datafiles_ui.data_directory", lambda settings: tmp_path
    )
    logs: list[tuple[str, str, bool]] = []
    answers = {"ok": True, "calls": []}

    def confirm(parent, count, size_hint, directory):
        answers["calls"].append((count, size_hint, directory))
        return answers["ok"]

    parent = QWidget()
    menu = FileMenu(parent)
    downloader = FakeDownloader()
    ui = DatafileDownloadUI(
        parent,
        menu,
        log=lambda source, message, ok=True: logs.append((source, message, ok)),
        downloader=downloader,
        confirm=confirm,
    )
    yield ui, menu, downloader, logs, answers, tmp_path
    datafiles.reset_catalog()


def test_declined_confirm_starts_nothing(rig):
    ui, menu, downloader, logs, answers, _tmp = rig
    answers["ok"] = False
    ui.request()
    assert downloader.started == [] and logs == []
    assert menu.actions()[-1].text() != "Cancel Asset Download"


def test_accepted_confirm_starts_logs_and_flips_menu(rig):
    ui, menu, downloader, logs, answers, tmp = rig
    ui.request()
    assert answers["calls"] == [(1, "about 2.1 GB", tmp)]
    assert downloader.started == [tmp]
    assert logs == [("assets", f"downloading 1 files into {tmp}", True)]
    action = next(a for a in menu.actions() if a.text() == "Cancel Asset Download")
    assert action is not None


def test_progress_and_summary_lines(rig):
    ui, menu, downloader, logs, _a, _t = rig
    ui.request()
    logs.clear()
    downloader.fileDone.emit(1, 3, "k1.h5", True)
    downloader.fileDone.emit(2, 3, "k2.h5", False)
    downloader.fileFailed.emit(3, 3, "k3.h5", "boom")
    downloader.finished.emit(FetchAllResult(("k1.h5",), ("k2.h5",), (("k3.h5", "boom"),), False, 3))
    assert logs == [
        ("assets", "[1/3] k1.h5 downloaded", True),
        ("assets", "[2/3] k2.h5 cached", True),
        ("assets", "[3/3] k3.h5: boom", False),
        ("assets", "asset download complete: 1 downloaded, 1 cached, 1 failed", False),
    ]
    assert any(a.text() == "Download All Assets…" for a in menu.actions())


def test_canceled_summary_and_failed_signal(rig):
    ui, menu, downloader, logs, _a, _t = rig
    ui.request()
    logs.clear()
    downloader.finished.emit(FetchAllResult(("a",), ("b",), (), True, 5))
    downloader.failed.emit("registry gone")
    assert logs[0] == ("assets", "asset download canceled after 2 of 5 files", True)
    assert logs[1][2] is False and "registry gone" in logs[1][1]
    assert any(a.text() == "Download All Assets…" for a in menu.actions())


def test_request_while_running_cancels(rig):
    ui, _menu, downloader, logs, answers, _t = rig
    downloader.running = True
    ui.request()
    assert downloader.canceled == 1
    assert answers["calls"] == [] and downloader.started == []
    assert logs == [
        ("assets", "canceling the asset download", True)
    ]


def test_catalog_problem_logs_and_skips_the_dialog(rig):
    ui, _menu, downloader, logs, answers, _t = rig
    datafiles._CatalogCache.instance = datafiles.Catalog((), {}, problem="registry gone")
    ui.request()
    assert answers["calls"] == [] and downloader.started == []
    assert logs == [("assets", "asset download unavailable: registry gone", False)]
