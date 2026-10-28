"""Tests for base/favorites.py: the Favorites menu's and palette's
backing store."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from _pva.base.favorites import (
    FAVORITES_FILENAME,
    Favorites,
    favorites_path,
    load_favorites,
    prune_missing,
    resolve_groups,
    save_favorites,
    template_key,
    template_path,
)
from _pva.base.paths import groups_dir
from _pva.base.templates import (
    Template,
    TemplateNode,
    TemplateTree,
    save_template,
    stock_groups,
    stock_groups_dir,
    user_groups,
)


def _make_tmpl(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    return save_template(
        Template(
            name=name,
            nodes=(TemplateNode(type="File", title="File", position=(0.0, 0.0)),),
            edges=(),
        ),
        directory,
    )


class TestDefaultPath:
    def test_default_path_is_under_pva_home(self, pva_home: Path) -> None:
        assert favorites_path() == pva_home / "user-settings" / FAVORITES_FILENAME


class TestLoadFavorites:
    def test_missing_file_is_empty(self, tmp_path: Path) -> None:
        assert load_favorites(tmp_path / "absent.yaml") == []

    def test_invalid_yaml_tolerated(self, tmp_path: Path) -> None:
        cfg = tmp_path / "f.yaml"
        cfg.write_text("favorites: [unclosed")
        assert load_favorites(cfg) == []

    def test_non_list_top_level_tolerated(self, tmp_path: Path) -> None:
        cfg = tmp_path / "f.yaml"
        cfg.write_text(yaml.safe_dump({"not": "a list"}))
        assert load_favorites(cfg) == []

    def test_malformed_items_dropped_and_deduplicated(self, tmp_path: Path) -> None:
        cfg = tmp_path / "f.yaml"
        cfg.write_text(
            yaml.safe_dump(
                [
                    {"kind": "node", "key": "Slice"},
                    "stray",
                    {"kind": "bogus", "key": "x"},
                    {"kind": "node", "key": 5},
                    {"kind": "group"},
                    {"kind": "node", "key": "Slice"},
                    {"kind": "group", "key": "stock:Slices/radial-slice"},
                ]
            )
        )
        assert load_favorites(cfg) == [
            ("node", "Slice"),
            ("group", "stock:Slices/radial-slice"),
        ]


class TestSaveFavorites:
    def test_round_trip_creates_parents(self, tmp_path: Path) -> None:
        target = tmp_path / "deep" / "dir" / "f.yaml"
        entries = [("node", "Slice"), ("group", "user:a/b")]
        assert save_favorites(entries, target) == target
        assert load_favorites(target) == entries
        assert yaml.safe_load(target.read_text()) == [
            {"kind": "node", "key": "Slice"},
            {"kind": "group", "key": "user:a/b"},
        ]


class TestTemplateKey:
    def test_stock_path(self) -> None:
        path = stock_groups_dir() / "Slices" / "radial-slice.pyvt"
        assert template_key(path) == "stock:Slices/radial-slice"

    def test_user_path_under_subfolder(self) -> None:
        path = groups_dir() / "Mine" / "thing.pyvt"
        assert template_key(path) == "user:Mine/thing"

    def test_outside_both_is_none(self, tmp_path: Path) -> None:
        assert template_key(tmp_path / "x.pyvt") is None

    def test_template_path_inverts_both_origins(self) -> None:
        stock = stock_groups_dir() / "Slices" / "radial-slice.pyvt"
        user = groups_dir() / "Mine" / "thing.pyvt"
        assert template_path(template_key(stock)) == stock
        assert template_path(template_key(user)) == user

    @pytest.mark.parametrize("key", ["x", "bogus:a", "user:../x", "user:", "user:a//b"])
    def test_template_path_rejects_malformed(self, key: str) -> None:
        assert template_path(key) is None


class TestPruneMissing:
    def test_drops_unregistered_node_and_missing_group_without_writing(
        self, pva_home: Path
    ) -> None:
        stock = stock_groups_dir() / "Slices" / "radial-slice.pyvt"
        entries = [
            ("node", "Slice"),
            ("node", "NoSuchType"),
            ("group", template_key(stock)),
            ("group", "user:gone"),
        ]
        out = prune_missing(entries, {"Slice"})
        assert out == [("node", "Slice"), ("group", template_key(stock))]
        assert not (pva_home / "user-settings" / FAVORITES_FILENAME).exists()


class TestResolveGroups:
    def test_labels_and_paths_in_key_order_unknown_skipped(self) -> None:
        saved = _make_tmpl(groups_dir(), "Mine")
        stock_key = "stock:Slices/radial-slice"
        user_key = template_key(saved)
        out = resolve_groups(
            [user_key, "user:unknown", stock_key], stock_groups(), user_groups()
        )
        assert [(k, label) for k, label, _p in out] == [
            (user_key, "Mine"),
            (stock_key, "Slices / Radial Slice"),
        ]
        assert out[0][2] == saved
        assert out[1][2] == template_path(stock_key)

    def test_empty_trees(self) -> None:
        assert resolve_groups(["user:a"], TemplateTree(), TemplateTree()) == []


class TestFavoritesStore:
    def test_add_remove_toggle_contains(self) -> None:
        fav = Favorites(autosave=False)
        assert fav.add(("node", "Slice")) is True
        assert fav.add(("node", "Slice")) is False
        assert ("node", "Slice") in fav
        assert fav.toggle(("node", "Slice")) is False
        assert ("node", "Slice") not in fav
        assert fav.toggle(("node", "Slice")) is True
        assert fav.remove(("node", "Slice")) is True
        assert fav.remove(("node", "Slice")) is False
        assert len(fav) == 0

    def test_clear_notifies_once_and_saves(self, tmp_path: Path) -> None:
        path = tmp_path / "favorites.yaml"
        fav = Favorites([("node", "Slice"), ("node", "Tracer")], path=path)
        calls: list[int] = []
        fav.subscribe(lambda: calls.append(1))
        assert fav.clear() is True
        assert fav.entries == [] and len(fav) == 0
        assert calls == [1]
        assert load_favorites(path) == []
        assert fav.clear() is False
        assert calls == [1]

    def test_order_dedup_and_kind_views(self) -> None:
        fav = Favorites(
            [("node", "B"), ("group", "user:g"), ("node", "A"), ("node", "B")],
            autosave=False,
        )
        assert fav.entries == [("node", "B"), ("group", "user:g"), ("node", "A")]
        assert fav.nodes == ["B", "A"]
        assert fav.groups == ["user:g"]
        assert list(fav) == fav.entries

    def test_rename_keeps_position(self) -> None:
        fav = Favorites(
            [("group", "user:a"), ("node", "X"), ("group", "user:b")], autosave=False
        )
        assert fav.rename(("group", "user:a"), ("group", "user:c")) is True
        assert fav.entries[0] == ("group", "user:c")
        assert fav.rename(("group", "user:zz"), ("group", "user:q")) is False

    def test_autosave_writes_and_loads_back(self, tmp_path: Path) -> None:
        target = tmp_path / "f.yaml"
        fav = Favorites(path=target)
        fav.add(("node", "Slice"))
        fav.add(("group", "user:g"))
        assert Favorites.load(target).entries == fav.entries
        fav.remove(("node", "Slice"))
        assert load_favorites(target) == [("group", "user:g")]

    def test_subscribers_called_once_per_change_not_on_noop(self) -> None:
        fav = Favorites(autosave=False)
        calls: list[int] = []
        fav.subscribe(lambda: calls.append(1))
        fav.add(("node", "Slice"))
        fav.add(("node", "Slice"))
        assert calls == [1]
        fav.toggle(("node", "Slice"))
        assert calls == [1, 1]
