"""Tests for _pva/base/plotter_theme.py: the Settings > Plotter page's
model over the pyvista theme pyvisual loads into ``pv.global_theme``.

Imports pyvista (no Qt needed); ``pva_home`` (autouse, conftest.py)
keeps every save/load off the real user config; ``restore_plotter_theme``
snapshots/restores ``pv.global_theme`` around every test.
"""

from __future__ import annotations

import tomllib

import pytest

from _pva.base.errors import ValidationError
from _pva.base.plotter_theme import (
    PLOTTER_SPECS,
    PLOTTER_TABS,
    load_plotter_theme,
    plotter_default,
    plotter_default_diff,
    plotter_theme_path,
    plotter_value,
    reset_plotter_defaults,
    save_plotter_theme,
    set_plotter_value,
    theme_get,
    validate_plotter_value,
)

pytestmark = pytest.mark.usefixtures("restore_plotter_theme")


class TestPlotterSpecs:
    def test_specs_cover_known_theme_keys(self) -> None:
        import pyvista as pv

        from _pva.base.plotter_theme import PLOTTER_TAB_OF

        theme = pv.themes.Theme()
        keys = [spec.key for spec in PLOTTER_SPECS]
        assert len(keys) == len(set(keys))
        for spec in PLOTTER_SPECS:
            theme_get(theme, spec.key)  # raises AttributeError on a bad path
            assert PLOTTER_TAB_OF[spec.key] in PLOTTER_TABS

    def test_volume_mapper_spec_in_rendering_group(self) -> None:
        from _pva.base.plotter_theme import PLOTTER_TAB_OF

        spec = next(s for s in PLOTTER_SPECS if s.key == "volume_mapper")
        assert PLOTTER_TAB_OF["volume_mapper"] == "Rendering"
        assert spec.choices == ("smart", "gpu", "fixed_point", "open_gl")
        assert plotter_default("volume_mapper") == "smart"


class TestPlotterDefaults:
    def test_defaults_are_pyvisual_values(self) -> None:
        import pyvisual  # noqa: F401 -- side effect: seeds pv.global_theme

        assert plotter_default("cmap") == "rainbow"
        assert plotter_default("font.family") == "courier"
        assert plotter_default("background") == "#212121"
        for spec in PLOTTER_SPECS:
            validate_plotter_value(spec.key, plotter_default(spec.key))

    def test_anti_aliasing_none_round_trip(self) -> None:
        import pyvista as pv

        set_plotter_value("anti_aliasing", "none")
        assert pv.global_theme.anti_aliasing is None
        assert plotter_value("anti_aliasing") == "none"


class TestValidatePlotterValue:
    def test_validate_rejects(self) -> None:
        before = plotter_value("background")
        with pytest.raises(ValidationError):
            validate_plotter_value("background", "not-a-color")
        with pytest.raises(ValidationError):
            validate_plotter_value("cmap", "not_a_real_colormap")
        with pytest.raises(ValidationError):
            validate_plotter_value("font.size", 999)
        with pytest.raises(ValidationError):
            validate_plotter_value("no.such.key", 1)
        assert plotter_value("background") == before

    def test_validate_rejects_a_type_mismatch(self) -> None:
        """A wrong-typed value must fail before the bounds/choices
        check runs -- a string INT, an int BOOL, a string BOOL, and a
        float INT are all refused (mirrors ``Settings._check_value_
        type``'s rule: int widens to float, bool never widens)."""
        for key, bad in (
            ("font.size", "big"),
            ("lighting", 3),
            ("axes.show", "yes"),
            ("multi_samples", 2.5),
            ("font.size", True),
        ):
            with pytest.raises(ValidationError):
                validate_plotter_value(key, bad)


class TestSaveAndLoad:
    def test_save_writes_only_overrides(self, tmp_path) -> None:
        path = tmp_path / "plotter.toml"
        set_plotter_value("background", "#123456")
        set_plotter_value("font.size", 20)

        out = save_plotter_theme(path)

        assert out == path
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
        assert doc["theme"] == {"background": "#123456", "font.size": 20}

        set_plotter_value("font.size", plotter_default("font.size"))
        save_plotter_theme(path)
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
        assert doc["theme"] == {"background": "#123456"}

    def test_save_with_no_overrides_still_writes_the_file(self, tmp_path) -> None:
        path = tmp_path / "plotter.toml"
        out = save_plotter_theme(path)
        assert out == path
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
        assert doc.get("theme", {}) == {}

    def test_plotter_theme_path_default(self) -> None:
        assert plotter_theme_path().name == "plotter.toml"

    def test_load_applies_and_reports(self, tmp_path) -> None:
        path = tmp_path / "plotter.toml"
        path.write_text(
            '[theme]\n"background" = "#654321"\n"font.size" = 20\n', encoding="utf-8"
        )

        message = load_plotter_theme(path)

        assert message is None
        assert plotter_value("background") == "#654321"
        assert plotter_value("font.size") == 20

    def test_load_skips_unknown_key_and_invalid_value_reporting_both(
        self, tmp_path
    ) -> None:
        path = tmp_path / "plotter.toml"
        path.write_text(
            '[theme]\n"background" = "#654321"\n"unknown.key" = 1\n"font.size" = 999\n',
            encoding="utf-8",
        )

        message = load_plotter_theme(path)

        assert message is not None
        assert "unknown.key" in message
        assert "font.size" in message
        assert plotter_value("background") == "#654321"  # the valid key still applied

    def test_load_reports_a_type_mismatch_and_leaves_the_value_alone(
        self, tmp_path
    ) -> None:
        path = tmp_path / "plotter.toml"
        path.write_text(
            '[theme]\n"font.size" = "big"\n"background" = "#654321"\n',
            encoding="utf-8",
        )
        before = plotter_value("font.size")

        message = load_plotter_theme(path)

        assert message is not None
        assert "font.size" in message
        assert plotter_value("font.size") == before  # untouched by the bad type
        assert plotter_value("background") == "#654321"  # the valid key still applied

    def test_load_garbage_toml_reports_and_applies_nothing(self, tmp_path) -> None:
        path = tmp_path / "plotter.toml"
        path.write_text("not valid toml [[[", encoding="utf-8")
        before = plotter_value("background")

        message = load_plotter_theme(path)

        assert message is not None
        assert plotter_value("background") == before

    def test_load_missing_file_returns_none(self, tmp_path) -> None:
        assert load_plotter_theme(tmp_path / "missing.toml") is None


class TestDiffAndReset:
    def test_reset_plotter_defaults(self) -> None:
        set_plotter_value("background", "#123456")
        set_plotter_value("font.size", 20)

        changed = reset_plotter_defaults()

        keys = {key for key, _old, _new in changed}
        assert {"background", "font.size"} <= keys
        assert plotter_default_diff() == []
