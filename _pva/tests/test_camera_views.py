"""Saved camera views: the Qt-free entry codec, tolerant file I/O and the
ordered store."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from _pva.base.camera_views import (
    CAMERA_VIEWS_FILENAME,
    CameraView,
    CameraViews,
    camera_views_path,
    load_camera_views,
    save_camera_views,
    view_from_entry,
    view_to_entry,
)

POSE = {
    "position": [1.0, 2.0, 3.0],
    "focal": [0.0, 0.0, 0.0],
    "up": [0.0, 0.0, 1.0],
    "view_angle": 30.0,
    "parallel": False,
}


def _view(name: str = "A", letterbox: float | None = None) -> CameraView:
    return CameraView(name, dict(POSE), "explicit", False, letterbox)


def _entry(**over) -> dict:
    entry = view_to_entry(_view())
    entry.update(over)
    return entry


class TestPath:
    def test_default_path_under_user_settings(self, pva_home: Path):
        path = camera_views_path()
        assert path.name == CAMERA_VIEWS_FILENAME
        assert path.parent == pva_home / "user-settings"


class TestEntryCodec:
    def test_key_order_and_round_trip(self):
        view = CameraView("V", dict(POSE), "los", True, 2.0)
        entry = view_to_entry(view)
        assert list(entry) == ["name", "camera", "view", "solar_north", "letterbox"]
        assert view_from_entry(entry) == view

    @pytest.mark.parametrize(
        "bad",
        [
            {"name": ""},
            {"name": "   "},
            {"name": 3},
            {"camera": {"position": [1, 2, 3]}},
            {"view": "sideways"},
            {"solar_north": "yes"},
            {"letterbox": -1.0},
            {"letterbox": 0},
            {"letterbox": True},
            {"letterbox": float("inf")},
            {"letterbox": "2"},
        ],
    )
    def test_malformed_entry_is_none(self, bad):
        assert view_from_entry(_entry(**bad)) is None

    def test_extra_or_missing_keys_are_none(self):
        assert view_from_entry({**_entry(), "extra": 1}) is None
        entry = _entry()
        del entry["view"]
        assert view_from_entry(entry) is None
        assert view_from_entry("junk") is None

    def test_name_is_stripped_and_letterbox_floated(self):
        view = view_from_entry(_entry(name="  Hi  ", letterbox=2))
        assert view.name == "Hi"
        assert view.letterbox == 2.0 and isinstance(view.letterbox, float)

    def test_letterbox_null_kept(self):
        assert view_from_entry(_entry(letterbox=None)).letterbox is None


class TestLoad:
    def test_missing_file(self, tmp_path: Path):
        assert load_camera_views(tmp_path / "none.yaml") == []

    def test_invalid_yaml(self, tmp_path: Path):
        path = tmp_path / "v.yaml"
        path.write_text("a: [unclosed", encoding="utf-8")
        assert load_camera_views(path) == []

    def test_non_list(self, tmp_path: Path):
        path = tmp_path / "v.yaml"
        path.write_text("a: 1\n", encoding="utf-8")
        assert load_camera_views(path) == []

    def test_malformed_dropped_and_duplicate_keeps_first(self, tmp_path: Path):
        path = tmp_path / "v.yaml"
        first = view_to_entry(_view("A"))
        dup = view_to_entry(CameraView("A", dict(POSE), "los", True, 1.5))
        other = view_to_entry(_view("B"))
        path.write_text(
            yaml.safe_dump([first, {"junk": 1}, _entry(name=""), dup, 7, other]),
            encoding="utf-8",
        )
        views = load_camera_views(path)
        assert [v.name for v in views] == ["A", "B"]
        assert views[0].view == "explicit"

    def test_save_shape_and_reload_equality(self, tmp_path: Path):
        path = tmp_path / "sub" / "v.yaml"
        views = [_view("A"), CameraView("B", dict(POSE), "fov", True, 2.5)]
        assert save_camera_views(views, path) == path
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert [list(e) for e in raw] == [
            ["name", "camera", "view", "solar_north", "letterbox"]
        ] * 2
        assert raw[1]["letterbox"] == 2.5
        assert load_camera_views(path) == views


class TestStore:
    def test_add_remove_rename(self):
        store = CameraViews(autosave=False)
        assert store.add(_view("A")) is True
        assert store.add(_view("A")) is False
        assert store.add(_view("  ")) is False
        assert store.add(_view("B")) is True
        assert store.names() == ["A", "B"]
        assert "A" in store and len(store) == 2
        assert [v.name for v in store] == ["A", "B"]
        assert store.remove("A") is True
        assert store.remove("A") is False
        assert store.names() == ["B"]

    def test_rename_keeps_order_and_content(self):
        store = CameraViews([_view("A"), _view("B", 2.0), _view("C")], autosave=False)
        assert store.rename("B", "  Bee ") is True
        assert store.names() == ["A", "Bee", "C"]
        assert store.get("Bee").letterbox == 2.0
        assert store.rename("A", "C") is False
        assert store.rename("A", "A") is False
        assert store.rename("A", "  ") is False
        assert store.rename("zzz", "Q") is False
        assert store.names() == ["A", "Bee", "C"]

    def test_unique_name(self):
        store = CameraViews(autosave=False)
        assert store.unique_name() == "View 1"
        store.add(_view("View 1"))
        assert store.unique_name() == "View 2"
        only2 = CameraViews([_view("View 2")], autosave=False)
        assert only2.unique_name() == "View 1"
        assert store.unique_name("Cam") == "Cam 1"

    def test_get_missing_is_none(self):
        assert CameraViews(autosave=False).get("x") is None

    def test_subscribe_fires_once_per_change_not_on_noop(self):
        store = CameraViews(autosave=False)
        calls: list[int] = []
        store.subscribe(lambda: calls.append(1))
        store.add(_view("A"))
        store.add(_view("A"))
        store.rename("A", "A")
        store.remove("zzz")
        assert len(calls) == 1
        store.rename("A", "B")
        store.remove("B")
        assert len(calls) == 3

    def test_unsubscribe(self):
        store = CameraViews(autosave=False)
        calls: list[int] = []

        def cb():
            calls.append(1)

        store.subscribe(cb)
        store.unsubscribe(cb)
        store.unsubscribe(cb)
        store.add(_view("A"))
        assert calls == []

    def test_autosave_writes_and_load_reads_back(self, tmp_path: Path):
        path = tmp_path / "v.yaml"
        store = CameraViews(path=path)
        store.add(_view("A", 2.0))
        store.add(_view("B"))
        store.rename("B", "C")
        assert path.exists()
        again = CameraViews.load(path)
        assert again.views() == store.views()

    def test_no_autosave_writes_nothing(self, tmp_path: Path):
        path = tmp_path / "v.yaml"
        CameraViews(path=path, autosave=False).add(_view("A"))
        assert not path.exists()
