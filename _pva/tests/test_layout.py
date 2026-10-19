"""Tests for base/layout.py: the pane-dock layout sidecar."""

from __future__ import annotations

import base64
from pathlib import Path

import yaml

from _pva.base.layout import (
    LAYOUT_FILENAME,
    LAYOUT_VERSION,
    LayoutState,
    layout_path,
    load_layout,
    save_layout,
)


class TestDefaultPath:
    def test_default_path_is_under_pva_home(self, pva_home: Path) -> None:
        assert layout_path() == pva_home / "user-settings" / LAYOUT_FILENAME


class TestLoadLayout:
    def test_missing_file_is_none(self, tmp_path: Path) -> None:
        assert load_layout(tmp_path / "absent.yaml") is None

    def test_round_trips_a_saved_state(self, tmp_path: Path) -> None:
        cfg = tmp_path / "layout.yaml"
        state = LayoutState(geometry=b"geo-bytes", state=b"state-bytes")
        save_layout(state, cfg)
        loaded = load_layout(cfg)
        assert loaded == state

    def test_wrong_version_is_none(self, tmp_path: Path) -> None:
        cfg = tmp_path / "layout.yaml"
        cfg.write_text(
            yaml.safe_dump(
                {"version": 2, "geometry": "AA==", "state": "AA=="}, sort_keys=False
            )
        )
        assert load_layout(cfg) is None

    def test_invalid_yaml_is_none(self, tmp_path: Path) -> None:
        cfg = tmp_path / "layout.yaml"
        cfg.write_text("version: [unclosed")
        assert load_layout(cfg) is None

    def test_non_mapping_top_level_is_none(self, tmp_path: Path) -> None:
        cfg = tmp_path / "layout.yaml"
        cfg.write_text(yaml.safe_dump(["not", "a", "mapping"]))
        assert load_layout(cfg) is None

    def test_bad_base64_is_none(self, tmp_path: Path) -> None:
        cfg = tmp_path / "layout.yaml"
        cfg.write_text(
            yaml.safe_dump(
                {"version": LAYOUT_VERSION, "geometry": "not base64!!", "state": "AA=="},
                sort_keys=False,
            )
        )
        assert load_layout(cfg) is None

    def test_missing_field_is_none(self, tmp_path: Path) -> None:
        cfg = tmp_path / "layout.yaml"
        cfg.write_text(
            yaml.safe_dump({"version": LAYOUT_VERSION, "geometry": "AA=="}, sort_keys=False)
        )
        assert load_layout(cfg) is None

    def test_empty_file_is_none(self, tmp_path: Path) -> None:
        cfg = tmp_path / "layout.yaml"
        cfg.write_text("")
        assert load_layout(cfg) is None


class TestSaveLayout:
    def test_creates_parent_directories(self, tmp_path: Path) -> None:
        cfg = tmp_path / "nested" / "dir" / "layout.yaml"
        save_layout(LayoutState(geometry=b"g", state=b"s"), cfg)
        assert cfg.exists()

    def test_file_carries_version_and_base64(self, tmp_path: Path) -> None:
        cfg = tmp_path / "layout.yaml"
        save_layout(LayoutState(geometry=b"geo", state=b"st"), cfg)
        data = yaml.safe_load(cfg.read_text())
        assert data["version"] == 1
        assert base64.b64decode(data["geometry"]) == b"geo"
        assert base64.b64decode(data["state"]) == b"st"

    def test_returns_the_written_path(self, tmp_path: Path) -> None:
        cfg = tmp_path / "layout.yaml"
        written = save_layout(LayoutState(geometry=b"g", state=b"s"), cfg)
        assert written == cfg
