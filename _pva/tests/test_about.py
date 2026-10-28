"""Tests for ``_pva/views/about.py`` (``AboutDialog``)."""

from __future__ import annotations

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from shiboken6 import isValid

from _pva.views.about import AboutDialog
from _pva.views.style import CHROME, METRICS


class TestAboutDialog:
    def test_title_and_fixed_size(self, offscreen_qapp):
        dialog = AboutDialog()
        assert dialog.windowTitle() == "About PyVisual Application"
        assert (dialog.width(), dialog.height()) == (
            int(METRICS["splash_width"]),
            int(METRICS["splash_height"]),
        )
        assert dialog.minimumSize() == dialog.maximumSize()

    def test_renders_logo_and_text(self, offscreen_qapp):
        dialog = AboutDialog()
        dialog.show()
        image = dialog.grab().toImage()
        blank = QImage(image.size(), image.format())
        blank.fill(QColor(CHROME["window"]))
        height = int(METRICS["splash_pad"] + METRICS["splash_logo_size"])
        region = (0, 0, image.width(), height)
        assert image.copy(*region) != blank.copy(*region)

    def test_close_button_is_default_and_closes(self, offscreen_qapp):
        dialog = AboutDialog()
        dialog.show()
        assert dialog.close_button.isDefault()
        dialog.close_button.click()
        offscreen_qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        offscreen_qapp.processEvents()
        assert not isValid(dialog)

    def test_escape_closes(self, offscreen_qapp):
        dialog = AboutDialog()
        dialog.show()
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
        offscreen_qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        offscreen_qapp.processEvents()
        assert not isValid(dialog)
