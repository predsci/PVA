"""Tests for _pva/base/capture.py: the pure, Qt-free File ▸ Export
helpers (SCHEMA, "Capture")."""

from __future__ import annotations

from datetime import datetime

from _pva.base.capture import (
    CAPTURE_STEM,
    capture_directory,
    capture_filename,
    screenshot_kwargs,
)
from _pva.base.paths import screenshots_dir
from _pva.base.settings import Settings


class TestCaptureFilename:
    def test_capture_filename_timestamp(self, tmp_path):
        when = datetime(2026, 9, 10, 14, 5, 3)
        path = capture_filename(tmp_path, when, stem=CAPTURE_STEM)
        assert path == tmp_path / "capture-20260910-140503.png"

    def test_capture_filename_collision_suffix(self, tmp_path):
        when = datetime(2026, 9, 10, 14, 5, 3)
        base = tmp_path / "capture-20260910-140503.png"
        base.write_bytes(b"")
        first = capture_filename(tmp_path, when, stem=CAPTURE_STEM)
        assert first == tmp_path / "capture-20260910-140503-1.png"
        first.write_bytes(b"")
        second = capture_filename(tmp_path, when, stem=CAPTURE_STEM)
        assert second == tmp_path / "capture-20260910-140503-2.png"

    def test_never_creates_anything(self, tmp_path):
        when = datetime(2026, 9, 10, 14, 5, 3)
        path = capture_filename(tmp_path, when, stem=CAPTURE_STEM)
        assert not path.exists()
        assert not tmp_path.exists() or list(tmp_path.iterdir()) == []


class TestCaptureDirectory:
    def test_capture_directory_default_and_override(self, tmp_path):
        settings = Settings()
        assert capture_directory(settings) == screenshots_dir()
        custom = tmp_path / "my_shots"
        settings.set("capture.directory", str(custom))
        assert capture_directory(settings) == custom

    def test_capture_directory_expands_user(self, monkeypatch):
        settings = Settings()
        settings.set("capture.directory", "~/shots")
        from pathlib import Path

        assert capture_directory(settings) == Path("~/shots").expanduser()

    def test_capture_directory_blank_after_whitespace_falls_back(self):
        settings = Settings()
        settings.set("capture.directory", "   ")
        assert capture_directory(settings) == screenshots_dir()


class TestScreenshotKwargs:
    def test_screenshot_kwargs_defaults(self):
        settings = Settings()
        assert screenshot_kwargs(settings) == {
            "scale": 1,
            "transparent_background": False,
        }

    def test_screenshot_kwargs_overrides(self):
        settings = Settings()
        settings.set("capture.scale", 3)
        settings.set("capture.transparent", "yes")
        assert screenshot_kwargs(settings) == {
            "scale": 3,
            "transparent_background": True,
        }
