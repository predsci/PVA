"""Tests for ``_pva/views/splash.py`` (``PvaSplash``) and
``_pva/views/branding.py``.

Both modules are pyvista-free; every test here uses the ungated
``offscreen_qapp`` fixture.
"""

from __future__ import annotations

import re
import time

import _pva
from _pva.views import branding
from _pva.views.splash import PvaSplash


class TestTick:
    def test_dots_cycle_zero_to_three_and_wrap(self, offscreen_qapp):
        splash = PvaSplash()
        assert splash._dots == 0
        for expected in (1, 2, 3, 0):
            splash.tick()
            assert splash._dots == expected


class TestDrawContents:
    def test_output_differs_from_the_undecorated_card(self, offscreen_qapp):
        """The base card pixmap (fill/border/logo) is already
        non-uniform on its own, so asserting the post-``drawContents``
        image is merely "not uniform" would pass even if
        ``drawContents`` painted nothing -- snapshot the image *before*
        the call and compare against that instead."""
        from PySide6.QtGui import QPainter

        splash = PvaSplash()
        image = splash.pixmap().toImage().copy()
        before = image.copy()
        painter = QPainter(image)
        try:
            splash.drawContents(painter)
        finally:
            painter.end()
        assert image != before

    def test_paint_identity_draws_name_and_version(self, offscreen_qapp):
        from PySide6.QtGui import QColor, QImage, QPainter

        from _pva.views.splash import paint_identity

        image = QImage(300, 200, QImage.Format.Format_ARGB32)
        image.fill(QColor("white"))
        before = image.copy()
        painter = QPainter(image)
        try:
            end_y = paint_identity(painter, 300.0, 10.0)
        finally:
            painter.end()
        assert image != before
        assert end_y > 10.0

    def test_app_version_matches_pva_dunder_version(self):
        assert branding.app_version() == _pva.__version__
        assert re.fullmatch(r"\d+\.\d+\.\d+[a-z]?", branding.app_version())

    def test_app_version_keeps_variant_suffix(self, monkeypatch):
        monkeypatch.setattr(_pva, "__version__", "1.10.1s")
        assert branding.app_version() == "1.10.1s"


class TestCopyright:
    def test_dunder_copyright_names_the_owner(self):
        assert _pva.__copyright__.startswith("©")
        assert "Predictive Science Inc." in _pva.__copyright__
        assert branding.app_copyright() == _pva.__copyright__

    def test_copyright_line_has_notice_and_license(self):
        assert _pva.__copyright__ in branding.COPYRIGHT_LINE
        assert "Apache 2.0" in branding.COPYRIGHT_LINE

    def test_paint_identity_advances_by_a_version_line(self, offscreen_qapp):
        from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter

        from _pva.views.splash import paint_identity
        from _pva.views.style import FONTS, METRICS

        image = QImage(440, 300, QImage.Format.Format_ARGB32)
        image.fill(QColor("white"))
        painter = QPainter(image)
        try:
            end_y = paint_identity(painter, 440.0, 10.0)
        finally:
            painter.end()
        title_font = QFont()
        title_font.setBold(bool(FONTS["splash_title_bold"]))
        title_font.setPointSizeF(float(FONTS["splash_title_size"]))
        version_font = QFont()
        version_font.setPointSizeF(float(FONTS["splash_version_size"]))
        gap = float(METRICS["splash_pad"]) / 4.0
        version_h = QFontMetrics(version_font).height()
        two_line_end = 10.0 + QFontMetrics(title_font).height() + gap + version_h + gap
        assert end_y >= two_line_end + version_h


class TestHoldThenFinish:
    def test_returns_after_hold_ms_timer_stopped_window_shown_splash_hidden(
        self, offscreen_qapp, restore_style
    ):
        from PySide6.QtWidgets import QWidget

        from _pva.views.style import APP

        APP["splash_hold_ms"] = 50
        splash = PvaSplash()
        splash.start()
        window = QWidget()
        assert not window.isVisible()
        start = time.monotonic()
        splash.hold_then_finish(window)
        elapsed = time.monotonic() - start
        assert elapsed >= 0.05
        assert window.isVisible()
        assert not splash._timer.isActive()
        assert not splash.isVisible()

    def test_zero_hold_returns_immediately_and_still_shows_window(
        self, offscreen_qapp, restore_style
    ):
        from PySide6.QtWidgets import QWidget

        from _pva.views.style import APP

        APP["splash_hold_ms"] = 0
        splash = PvaSplash()
        splash.start()
        window = QWidget()
        start = time.monotonic()
        splash.hold_then_finish(window)
        elapsed = time.monotonic() - start
        assert elapsed < 0.05
        assert window.isVisible()


class TestSplashHoldDefault:
    def test_shipped_default_is_half_a_second(self):
        from _pva.views import style

        assert int(style._DEFAULTS["app"]["splash_hold_ms"]) == 500


class TestStartFirstPaint:
    def test_start_waits_for_the_first_paint(self, offscreen_qapp):
        splash = PvaSplash()
        assert splash._painted is False
        splash.start()
        assert splash._painted is True
        assert splash.isVisible()


class TestBranding:
    def test_app_icon_is_not_null(self, offscreen_qapp):
        icon = branding.app_icon()
        assert not icon.isNull()

    def test_logo_pixmap_is_64_wide(self, offscreen_qapp):
        pixmap = branding.logo_pixmap(64)
        assert not pixmap.isNull()
        assert pixmap.width() == 64

    def test_logo_asset_is_square_with_transparent_corner(self, offscreen_qapp):
        pixmap = branding.logo_pixmap(256)
        assert pixmap.width() == pixmap.height()
        image = pixmap.toImage()
        corner = image.pixelColor(0, 0)
        assert corner.alpha() == 0


class TestRunReferencesHoldThenFinish:
    def test_run_py_calls_hold_then_finish_not_the_old_name(self):
        from pathlib import Path

        import _pva.run

        text = Path(_pva.run.__file__).read_text(encoding="utf-8")
        assert "hold_then_finish(" in text
        assert "hold_min_then_finish" not in text
