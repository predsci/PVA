"""Tests for base/recents.py: the File > Open Recent ▸ backing store."""

from __future__ import annotations

from pathlib import Path

import yaml

from _pva.base.recents import (
    MAX_RECENTS,
    RECENTS_FILENAME,
    clear_recents,
    load_recents,
    normalize_entry,
    prune_missing,
    push_recent,
    recents_path,
)


class TestDefaultPath:
    def test_default_path_is_under_pva_home(self, pva_home: Path) -> None:
        assert recents_path() == pva_home / "user-settings" / RECENTS_FILENAME


class TestLoadRecents:
    def test_missing_file_is_empty(self, tmp_path: Path) -> None:
        assert load_recents(tmp_path / "absent.yaml") == []

    def test_round_trips_a_saved_list(self, tmp_path: Path) -> None:
        cfg = tmp_path / "recent.yaml"
        cfg.write_text(yaml.safe_dump(["a.pyv", "b.pyv"]))
        assert load_recents(cfg) == ["a.pyv", "b.pyv"]

    def test_non_list_top_level_tolerated(self, tmp_path: Path) -> None:
        cfg = tmp_path / "recent.yaml"
        cfg.write_text(yaml.safe_dump({"not": "a list"}))
        assert load_recents(cfg) == []

    def test_invalid_yaml_tolerated(self, tmp_path: Path) -> None:
        cfg = tmp_path / "recent.yaml"
        cfg.write_text("recent: [unclosed")
        assert load_recents(cfg) == []

    def test_non_string_items_dropped(self, tmp_path: Path) -> None:
        cfg = tmp_path / "recent.yaml"
        cfg.write_text(yaml.safe_dump(["a.pyv", 5, None, "b.pyv"]))
        assert load_recents(cfg) == ["a.pyv", "b.pyv"]

    def test_empty_file_is_empty(self, tmp_path: Path) -> None:
        cfg = tmp_path / "recent.yaml"
        cfg.write_text("")
        assert load_recents(cfg) == []


class TestNormalizeEntry:
    def test_absolutizes_a_relative_path(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        assert normalize_entry("session.pyv") == str(tmp_path / "session.pyv")

    def test_absolute_path_unchanged_in_shape(self, tmp_path: Path) -> None:
        absolute = tmp_path / "session.pyv"
        assert normalize_entry(absolute) == str(absolute)

    def test_does_not_resolve_symlinks(self, tmp_path: Path) -> None:
        real_dir = tmp_path / "real"
        real_dir.mkdir()
        target = real_dir / "session.pyv"
        target.write_text("x")
        link_dir = tmp_path / "link"
        link_dir.symlink_to(real_dir)
        via_link = link_dir / "session.pyv"
        # normalize_entry keeps the path the caller actually used, not
        # its resolved (symlink-free) form.
        assert normalize_entry(via_link) == str(via_link)


class TestPushRecent:
    def test_newest_first(self, tmp_path: Path) -> None:
        cfg = tmp_path / "recent.yaml"
        push_recent("a.pyv", cfg)
        push_recent("b.pyv", cfg)
        assert load_recents(cfg) == [normalize_entry("b.pyv"), normalize_entry("a.pyv")]

    def test_dedup_moves_existing_entry_to_front(self, tmp_path: Path) -> None:
        cfg = tmp_path / "recent.yaml"
        push_recent("a.pyv", cfg)
        push_recent("b.pyv", cfg)
        push_recent("a.pyv", cfg)
        entries = load_recents(cfg)
        assert entries == [normalize_entry("a.pyv"), normalize_entry("b.pyv")]
        assert len(entries) == 2  # no duplicate

    def test_capped_at_max_recents(self, tmp_path: Path) -> None:
        cfg = tmp_path / "recent.yaml"
        for i in range(MAX_RECENTS + 5):
            push_recent(f"session-{i}.pyv", cfg)
        entries = load_recents(cfg)
        assert len(entries) == MAX_RECENTS
        # newest survive, oldest fall off the end
        assert entries[0] == normalize_entry(f"session-{MAX_RECENTS + 4}.pyv")

    def test_entries_are_normalized(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        cfg = tmp_path / "recent.yaml"
        push_recent("session.pyv", cfg)
        assert load_recents(cfg) == [str(tmp_path / "session.pyv")]


class TestClearRecents:
    def test_empties_the_list(self, tmp_path: Path) -> None:
        cfg = tmp_path / "recent.yaml"
        push_recent("a.pyv", cfg)
        assert load_recents(cfg) != []
        clear_recents(cfg)
        assert load_recents(cfg) == []


class TestPruneMissing:
    def test_pure_no_write(self, tmp_path: Path) -> None:
        existing = tmp_path / "exists.pyv"
        existing.write_text("x")
        missing = str(tmp_path / "gone.pyv")
        result = prune_missing([str(existing), missing])
        assert result == [str(existing)]

    def test_empty_list(self) -> None:
        assert prune_missing([]) == []

    def test_all_missing(self, tmp_path: Path) -> None:
        assert prune_missing([str(tmp_path / "gone.pyv")]) == []
