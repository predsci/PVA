"""Tests for base/paths.py -- the PVA home folder resolution.

The autouse ``pva_home`` fixture (conftest.py) already points
``PVA_HOME`` at a tmp directory for every test in the suite; these
tests exercise the resolution logic itself, including the platform-
default branches with ``PVA_HOME`` explicitly unset.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from _pva.base import paths as paths_mod
from _pva.base.paths import (
    USER_SETTINGS_DIRNAME,
    atomic_target,
    canonical_path,
    cache_dir,
    config_dir,
    ensure_dir,
    groups_dir,
    pva_home,
    screenshots_dir,
    sessions_dir,
    templates_dir,
)


class TestEnvOverride:
    def test_pva_home_env_wins(self, tmp_path, monkeypatch):
        target = tmp_path / "custom_home"
        monkeypatch.setenv("PVA_HOME", str(target))
        assert pva_home() == target

    def test_resolved_fresh_every_call(self, tmp_path, monkeypatch):
        first = tmp_path / "first"
        second = tmp_path / "second"
        monkeypatch.setenv("PVA_HOME", str(first))
        assert pva_home() == first
        monkeypatch.setenv("PVA_HOME", str(second))
        assert pva_home() == second


class TestPlatformDefaults:
    def test_macos_default(self, monkeypatch):
        monkeypatch.delenv("PVA_HOME", raising=False)
        monkeypatch.setattr(paths_mod.sys, "platform", "darwin")
        assert pva_home() == Path("~/Library/Application Support/pva").expanduser()

    def test_windows_default_uses_appdata(self, tmp_path, monkeypatch):
        monkeypatch.delenv("PVA_HOME", raising=False)
        monkeypatch.setattr(paths_mod.sys, "platform", "win32")
        monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
        assert pva_home() == tmp_path / "roaming" / "pva"

    def test_windows_default_without_appdata(self, monkeypatch):
        monkeypatch.delenv("PVA_HOME", raising=False)
        monkeypatch.setattr(paths_mod.sys, "platform", "win32")
        monkeypatch.delenv("APPDATA", raising=False)
        assert pva_home() == Path("~/AppData/Roaming/pva").expanduser()

    def test_linux_default_xdg_data_home(self, tmp_path, monkeypatch):
        monkeypatch.delenv("PVA_HOME", raising=False)
        monkeypatch.setattr(paths_mod.sys, "platform", "linux")
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
        assert pva_home() == tmp_path / "xdg" / "pva"

    def test_linux_default_without_xdg(self, monkeypatch):
        monkeypatch.delenv("PVA_HOME", raising=False)
        monkeypatch.setattr(paths_mod.sys, "platform", "linux")
        monkeypatch.delenv("XDG_DATA_HOME", raising=False)
        assert pva_home() == Path("~/.local/share/pva").expanduser()


class TestSubdirs:
    def test_config_dir_is_user_settings_subfolder(self):
        assert config_dir() == pva_home() / "user-settings"
        assert config_dir() == pva_home() / USER_SETTINGS_DIRNAME

    def test_subdir_names(self):
        home = pva_home()
        assert groups_dir() == home / "groups"
        assert templates_dir() == home / "templates"
        assert sessions_dir() == home / "sessions"
        assert not hasattr(paths_mod, "tmp_dir")
        assert cache_dir() == home / "cache"
        assert screenshots_dir() == home / "screenshots"

    def test_ensure_dir_creates_and_returns(self, tmp_path):
        target = tmp_path / "a" / "b" / "c"
        assert not target.exists()
        result = ensure_dir(target)
        assert result == target
        assert target.is_dir()

    def test_ensure_dir_idempotent(self, tmp_path):
        target = tmp_path / "already"
        target.mkdir()
        ensure_dir(target)  # must not raise on an existing dir
        assert target.is_dir()


class TestDownstreamPaths:
    def test_settings_path_under_user_settings(self):
        from _pva.base.settings import Settings

        assert Settings().path == config_dir() / "settings.yaml"
        assert Settings().path.parent.parent == pva_home()

    def test_stylesheet_path_under_user_settings(self):
        from _pva.views.style import stylesheet_path

        assert stylesheet_path() == config_dir() / "style.toml"

    def test_other_config_files_under_user_settings(self):
        from _pva.base.favorites import favorites_path
        from _pva.base.layout import layout_path
        from _pva.base.plotter_theme import plotter_theme_path
        from _pva.base.recents import recents_path

        for path in (favorites_path(), layout_path(), plotter_theme_path(), recents_path()):
            assert path.parent == pva_home() / "user-settings"

    def test_spacecraft_cache_under_home(self):
        from _pva.base.engines.spacecraft import default_cache_dir

        assert default_cache_dir() == pva_home() / "cache" / "spacecraft"


class TestAtomicTarget:
    def test_replaces_content_and_leaves_no_partial(self, tmp_path):
        target = tmp_path / "out.txt"
        target.write_text("old")
        with atomic_target(target) as tmp:
            assert tmp.parent == target.parent
            assert tmp.name.startswith(".out.txt.") and tmp.suffix == ".partial"
            assert target.read_text() == "old"
            tmp.write_text("new")
        assert target.read_text() == "new"
        assert not list(tmp_path.glob(".*.partial"))

    def test_creates_a_missing_target(self, tmp_path):
        target = tmp_path / "fresh.txt"
        with atomic_target(target) as tmp:
            tmp.write_text("x")
        assert target.read_text() == "x"

    def test_exception_keeps_the_old_target_and_removes_the_temp(self, tmp_path):
        target = tmp_path / "out.txt"
        target.write_bytes(b"old bytes")
        with pytest.raises(RuntimeError, match="boom"):
            with atomic_target(target) as tmp:
                tmp.write_text("half")
                raise RuntimeError("boom")
        assert target.read_bytes() == b"old bytes"
        assert not list(tmp_path.glob(".*.partial"))


class TestCanonicalPath:
    def test_expands_home(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        assert canonical_path("~/a.h5") == os.path.realpath(tmp_path / "a.h5")

    def test_resolves_a_symlinked_directory(self, tmp_path):
        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real, target_is_directory=True)
        assert canonical_path(link / "f.h5") == os.path.realpath(real / "f.h5")
