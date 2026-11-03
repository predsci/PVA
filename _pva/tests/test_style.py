"""Tests for _pva/views/style.py: color/pen/font resolution and the
TOML stylesheet loader.
"""

from __future__ import annotations

import importlib.resources
import re
import subprocess
import sys
import warnings as _warnings
from pathlib import Path

import pytest

from _pva.base.nodes import (  # noqa: F401 -- populate NODE_REGISTRY
    constructors,
    functions,
    generators,
    materializers,
    primitives,
    snapshot,
)
from _pva.base.errors import ValidationError
from _pva.base.nodes.abc import CURRENCIES, Kind
from _pva.base import NODE_REGISTRY
from _pva.views import style


def _luminance(hex_color: str) -> float:
    """WCAG relative luminance of a hex color (0.0-1.0)."""
    from PySide6.QtGui import QColor

    c = QColor(hex_color)
    chans = []
    for v in (c.redF(), c.greenF(), c.blueF()):
        chans.append(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
    r, g, b = chans
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a: str, b: str) -> float:
    """WCAG contrast ratio between two hex colors (>=1.0)."""
    la, lb = _luminance(a), _luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _snapshot_chrome(app):
    """Save ``app``'s stylesheet/palette/style-name/font -- the same
    four things :func:`~_pva.views.style.apply_chrome` touches -- for a
    test that calls ``apply_chrome`` directly (outside the
    ``applied_chrome`` fixture) and must restore them itself."""
    return (app.styleSheet(), app.palette(), app.style().objectName(), app.font())


def _restore_chrome(app, saved) -> None:
    sheet, palette, style_name, font = saved
    app.setStyleSheet(sheet)
    app.setPalette(palette)
    app.setStyle(style_name)
    app.setFont(font)


class TestStyle:
    def test_currency_colors_cover_all_currencies(self):
        assert set(style.CURRENCY_COLORS) == set(CURRENCIES)

    def test_port_color_subtypes_share_base_hue(self):
        grid = style.port_color(Kind("dataset", "grid"))
        stack = style.port_color(Kind("dataset", "stack"))
        base = style.port_color(Kind("dataset"))
        assert grid.name() == stack.name() == base.name()

    def test_port_color_distinct_across_currencies(self):
        names = {style.port_color(Kind(c)).name() for c in CURRENCIES}
        assert len(names) == len(CURRENCIES)

    def test_port_color_none_falls_back(self):
        color = style.port_color(None)
        assert color.isValid()
        for currency in CURRENCIES:
            assert color.name() != style.port_color(Kind(currency)).name()

    def test_edge_styles_vocabulary(self):
        expected = {
            "data_color",
            "data_width",
            "component_color",
            "component_width",
            "event_color",
            "event_width",
            "event_dash_on",
            "event_dash_off",
            "ghost_width",
            "ghost_dash_on",
            "ghost_dash_off",
            "hit_width",
            "min_tangent",
            "elbow_stub",
            "elbow_radius",
            "waypoint_size",
            "cut_width",
            "cut_dash_on",
            "cut_dash_off",
            "cut_icon_size",
        }
        assert set(style.EDGE_STYLES) == expected
        # Data and component edges are neutral gray.
        assert style.EDGE_STYLES["data_color"] == style.EDGE_STYLES["component_color"]

    def test_edge_pen_factories(self):
        from PySide6.QtCore import Qt

        data_pen = style.edge_pen("data")
        assert data_pen.style() == Qt.PenStyle.SolidLine
        component_pen = style.edge_pen("component")
        assert component_pen.widthF() == style.EDGE_STYLES["component_width"]
        with pytest.raises(KeyError):
            style.edge_pen("nope")
        with pytest.raises(KeyError):
            style.edge_pen("control")

    def test_badge_palette_complete_and_distinct(self):
        expected = {"dirty", "evaluating", "clean", "error", "pending"}
        assert set(style.BADGE_PALETTE) == expected
        names = {style.state_color(b).name() for b in expected}
        assert len(names) == len(expected)

    def test_state_color_unknown_falls_back(self):
        color = style.state_color("bogus")
        assert color.isValid()
        assert color.name() == style.state_color("also-bogus").name()

    def test_badge_glyphs_cover_palette_and_are_distinct(self):
        assert set(style.BADGE_GLYPHS) == set(style.BADGE_PALETTE)
        glyphs = [style.state_glyph(b) for b in style.BADGE_GLYPHS]
        assert len(set(glyphs)) == len(glyphs)
        assert all(glyphs)

    def test_state_glyph_unknown_falls_back(self):
        assert style.state_glyph("bogus") == style.state_glyph("also-bogus")
        assert style.state_glyph("bogus") not in style.BADGE_GLYPHS.values()

    def test_badge_font_tracks_badge_size(self, restore_style):
        font = style.badge_font()
        assert font.bold()
        assert font.pixelSize() == int(style.METRICS["badge_size"])
        style.METRICS["badge_size"] = 14
        assert style.badge_font().pixelSize() == 14

    def test_feedback_constants(self):
        for key in (
            "hue",
            "error",
            "flash_ms",
            "tick_ms",
            "dash_step",
            "dash_on",
            "dash_off",
            "width",
            "glow",
            "glow_alpha",
            "glow_radius",
            "glow_period_ms",
            "glow_floor",
            "glow_layers",
            "edge_style",
            "dot_radius",
            "dot_glow_radius",
            "dot_speed",
        ):
            assert key in style.FEEDBACK
        assert "flash_stagger_ms" not in style.FEEDBACK
        assert "flash_cap" not in style.FEEDBACK
        assert style.FEEDBACK["edge_style"] == "dot"
        assert int(style.FEEDBACK["flash_ms"]) > 0
        assert style.FEEDBACK["error"] == style.BADGE_PALETTE["error"]
        assert style.FEEDBACK["hue"] == style.BADGE_PALETTE["evaluating"]

    def test_canvas_font_roles(self):
        from PySide6.QtGui import QFont

        # Title's size defaults to 0 -- canvas_font leaves QFont's own
        # (platform) default point size untouched.
        title = style.canvas_font("title")
        assert title.bold() == bool(style.FONTS["title_bold"])
        assert title.pointSizeF() == QFont().pointSizeF()
        port_label = style.canvas_font("port_label")
        assert port_label.pointSizeF() == style.FONTS["port_label_size"]
        assert not port_label.bold()

    def test_type_icon_degrades_gracefully(self, offscreen_qapp):
        from PySide6.QtGui import QIcon

        # Needs the QApplication: a first qtawesome call without one
        # leaves its font singleton broken for the rest of the process,
        # so every later icon in the same worker would be null.
        # Known type: a QIcon.
        icon = style.type_icon("Plot")
        assert isinstance(icon, QIcon)
        # Unknown type: a null QIcon, never a raise.
        missing = style.type_icon("NoSuchNodeType")
        assert isinstance(missing, QIcon)
        assert missing.isNull()

    def test_aggregate_badge_precedence(self):
        assert style.aggregate_badge([]) == "clean"
        assert style.aggregate_badge(["clean", "clean"]) == "clean"
        assert style.aggregate_badge(["clean", "dirty"]) == "dirty"
        assert style.aggregate_badge(["dirty", "pending", "clean"]) == "pending"
        assert style.aggregate_badge(["dirty", "evaluating"]) == "evaluating"
        assert style.aggregate_badge(["evaluating", "error", "clean"]) == "error"


class TestChrome:
    """The application chrome palette/QSS -- Qt widgets outside the
    canvas/viewport (menus, dialogs, docks)."""

    def test_chrome_round_trips_through_default_stylesheet(
        self, tmp_path, restore_style
    ):
        sheet = tmp_path / "style.toml"
        written = style.write_default_stylesheet(sheet)
        assert written == sheet
        text = sheet.read_text(encoding="utf-8")
        assert "[chrome]" in text
        for key in style.CHROME:
            assert f"{key} = " in text

    def test_build_palette_maps_roles_from_chrome(self):
        from PySide6.QtGui import QColor, QPalette

        # Constructible without a QApplication (QPalette is QtGui).
        palette = style.build_palette()
        cases = {
            QPalette.ColorRole.Window: style.CHROME["window"],
            QPalette.ColorRole.Base: style.CHROME["surface"],
            QPalette.ColorRole.Text: style.CHROME["text"],
            QPalette.ColorRole.Button: style.CHROME["surface_raised"],
            QPalette.ColorRole.Highlight: style.CHROME["highlight"],
        }
        for role, expected in cases.items():
            assert (
                palette.color(QPalette.ColorGroup.Active, role).name()
                == QColor(expected).name()
            )
        disabled_text = palette.color(
            QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text
        )
        assert disabled_text.name() == QColor(style.CHROME["text_disabled"]).name()

    def test_chrome_qss_contains_tooltip_and_dock_colors(self):
        qss = style.chrome_qss()
        assert style.CHROME["tooltip"] in qss
        assert style.CHROME["tooltip_text"] in qss
        assert "QDockWidget::title" in qss
        assert style.CHROME["surface_raised"] in qss

    def test_warning_severity_color_and_chrome_token(self):
        assert "warning" in style.SEVERITY_COLORS
        tokens = style.chrome_tokens()
        assert tokens["severity_warning"] == style.SEVERITY_COLORS["warning"]
        diameter = int(style.METRICS["unread_badge_diameter"])
        assert tokens["unread_badge_diameter"] == f"{diameter}px"
        assert tokens["unread_badge_radius"] == f"{diameter // 2}px"
        assert "@severity_warning" in (
            Path(style.__file__).parent / "chrome.qss"
        ).read_text(encoding="utf-8")

    def test_chrome_qss_uses_focus_token(self):
        qss = style.chrome_qss()
        assert ":focus" in qss
        assert style.CHROME["focus"] in qss

    def test_chrome_qss_has_a_toggle_switch_rule(self):
        """Every BOOL editor is a ``superqt.QToggleSwitch`` -- chrome.qss
        carries a matching rule with its three color ``qproperty-*``
        lines (no ``QCheckBox`` rule -- the kind it replaced)."""
        qss = style.chrome_qss()
        assert "QToggleSwitch" in qss
        assert "qproperty-onColor" in qss
        assert "qproperty-offColor" in qss
        assert "qproperty-handleColor" in qss
        assert "QCheckBox" not in qss

    def test_app_carries_the_new_superqt_tokens(self):
        """The Advanced disclosure's animation duration and the
        searchable-combo threshold."""
        assert int(style.APP["collapsible_ms"]) > 0
        assert int(style.APP["searchable_choice_min"]) > 0

    def test_default_title_band_keeps_title_text_legible(self):
        """The unregistered-type band (``title_default``) must keep the
        title text readable -- WCAG-style contrast >= 3:1."""
        assert (
            _contrast(style.DEFAULT_TITLE_COLOR, style.CANVAS_COLORS["title_text"])
            >= 3.0
        )

    def test_qta_icon_uses_chrome_icon_color(self, monkeypatch):
        import qtawesome as qta

        captured: dict[str, object] = {}

        def fake_icon(key, **kwargs):
            from PySide6.QtGui import QIcon

            captured.update(kwargs)
            return QIcon()

        monkeypatch.setattr(qta, "icon", fake_icon)
        style.qta_icon("fa5s.circle")
        assert captured.get("color") == style.CHROME["icon"]

    def test_qta_icon_color_override(self, monkeypatch):
        """An explicit ``color`` overrides the default chrome icon tint
        (the node header's family-band icon)."""
        import qtawesome as qta

        captured: dict[str, object] = {}

        def fake_icon(key, **kwargs):
            from PySide6.QtGui import QIcon

            captured.update(kwargs)
            return QIcon()

        monkeypatch.setattr(qta, "icon", fake_icon)
        style.qta_icon("fa5s.circle", color="#123456")
        assert captured.get("color") == "#123456"

    def test_new_viewport_and_canvas_colors_present_and_valid(self):
        from PySide6.QtGui import QColor

        assert QColor(style.CANVAS_COLORS["background"]).isValid()

    def test_viewport_letterbox_color_present_and_valid(self):
        """The letterbox bars' color token, editable on the Style
        page."""
        from PySide6.QtGui import QColor

        assert QColor(str(style.APP["viewport_letterbox"])).isValid()

    def test_title_color_selected_variant_differs_every_family(self):
        for type_name, spec in NODE_REGISTRY.items():
            base = style.title_color(type_name)
            selected = style.title_color(type_name, selected=True)
            assert base.name() != selected.name(), spec.family

    def test_apply_chrome_installs_sheet_and_palette(self, applied_chrome):
        from PySide6.QtGui import QColor, QPalette

        app = applied_chrome
        assert app.styleSheet() == style.chrome_qss()
        window_color = app.palette().color(
            QPalette.ColorGroup.Active, QPalette.ColorRole.Window
        )
        assert window_color.name() == QColor(style.CHROME["window"]).name()

    def test_apply_chrome_leaves_fusion_active_once_the_sheet_is_cleared(
        self, applied_chrome
    ):
        app = applied_chrome
        app.setStyleSheet("")
        assert app.style().objectName().lower() == "fusion"

    def test_field_widgets_meet_field_min_h_under_the_applied_chrome(
        self, applied_chrome
    ):
        from PySide6.QtWidgets import QComboBox, QLineEdit, QPushButton, QSpinBox

        min_h = int(style.METRICS["field_min_h"])
        for cls in (QLineEdit, QSpinBox, QComboBox, QPushButton):
            widget = cls()
            assert widget.minimumSizeHint().height() >= min_h, cls

    def test_style_module_import_is_pyvista_free(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys\n"
                "import _pva.views.style\n"
                "assert 'pyvista' not in sys.modules, sorted(sys.modules)\n",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr


class TestRobotoCondensedFonts:
    """The bundled Roboto Condensed variable TTFs
    (``_pva/views/fonts/``), registered once at startup
    (:func:`~_pva.views.style.load_app_fonts`) and applied app-wide by
    :func:`~_pva.views.style.apply_chrome` via the ``FONTS
    ["family"]`` / ``FONTS["base_size"]`` keys -- everywhere except the
    terminal pane, which always builds its own font from ``FONTS
    ["terminal_family"]``."""

    def test_new_keys_present_and_in_shipped_toml(self, tmp_path):
        assert style.FONTS["family"] == "Roboto Condensed"
        assert style.FONTS["base_size"] == 0
        sheet = tmp_path / "style.toml"
        written = style.write_default_stylesheet(sheet)
        assert written == sheet
        text = sheet.read_text(encoding="utf-8")
        assert "family = " in text
        assert "base_size = " in text

    def test_load_app_fonts_returns_roboto_condensed(self, offscreen_qapp):
        families = style.load_app_fonts()
        assert "Roboto Condensed" in families

    def test_load_app_fonts_idempotent(self, offscreen_qapp, monkeypatch):
        from PySide6.QtGui import QFontDatabase

        monkeypatch.setattr(style._font_state, "families", None)
        calls: list[str] = []
        orig = QFontDatabase.addApplicationFont

        def spy(path: str) -> int:
            calls.append(path)
            return orig(path)

        monkeypatch.setattr(QFontDatabase, "addApplicationFont", spy)
        first = style.load_app_fonts()
        assert "Roboto Condensed" in first
        assert calls  # the first call actually registered something
        n_calls = len(calls)
        second = style.load_app_fonts()
        assert second == first
        assert len(calls) == n_calls  # no re-registration on the 2nd call
        assert style._font_state.families == first

    def test_apply_chrome_sets_family_everywhere_but_the_terminal(self, applied_chrome):
        from PySide6.QtGui import QFont

        from _pva.views.panes import TerminalPane

        app = applied_chrome
        assert app.font().family() == "Roboto Condensed"
        assert style.canvas_font("caption").family() == "Roboto Condensed"
        assert QFont().family() == "Roboto Condensed"
        pane = TerminalPane()
        assert pane._text.font().family() == str(style.FONTS["terminal_family"])

    def test_unavailable_family_warns_once_and_leaves_font_unchanged(
        self, offscreen_qapp, restore_style
    ):
        app = offscreen_qapp
        saved = _snapshot_chrome(app)
        try:
            style.FONTS["family"] = "No Such Font 123"
            with pytest.warns(UserWarning, match="No Such Font 123") as record:
                style.apply_chrome(app)
            assert len(record) == 1
            assert app.font().family() == saved[3].family()
        finally:
            _restore_chrome(app, saved)

    def test_blank_family_is_silent_and_leaves_font_unchanged(
        self, offscreen_qapp, restore_style
    ):
        app = offscreen_qapp
        saved = _snapshot_chrome(app)
        try:
            style.FONTS["family"] = ""
            with _warnings.catch_warnings():
                _warnings.simplefilter("error")
                style.apply_chrome(app)
            assert app.font().family() == saved[3].family()
        finally:
            _restore_chrome(app, saved)

    def test_ofl_licence_ships_alongside_the_ttfs(self):
        fonts_dir = importlib.resources.files("_pva.views") / "fonts"
        names = {p.name for p in fonts_dir.iterdir()}
        assert "OFL.txt" in names
        ttfs = {n for n in names if n.endswith(".ttf")}
        assert len(ttfs) == 2


class TestRenderQss:
    """:func:`~_pva.views.style.render_qss` -- pure token substitution."""

    def test_substitutes_every_token(self):
        rendered = style.render_qss("color: @a; padding: @b;", {"a": "red", "b": "4px"})
        assert rendered == "color: red; padding: 4px;"

    def test_unknown_token_raises_naming_it(self):
        with pytest.raises(ValueError, match="bogus"):
            style.render_qss("color: @bogus;", {"a": "red"})

    def test_shared_prefix_tokens_resolve_to_the_longest_key(self):
        tokens = {"text": "A", "text_secondary": "B"}
        assert style.render_qss("@text_secondary", tokens) == "B"
        assert style.render_qss("@text", tokens) == "A"


class TestChromeAsset:
    """The shipped ``chrome.qss`` token-template asset and
    :func:`~_pva.views.style.chrome_tokens`."""

    def _asset_text(self) -> str:
        return (
            importlib.resources.files("_pva.views") / style.CHROME_QSS_NAME
        ).read_text(encoding="utf-8")

    def test_asset_file_exists(self):
        assert (
            importlib.resources.files("_pva.views") / style.CHROME_QSS_NAME
        ).is_file()

    def test_renders_clean_and_longer_than_the_fallback(self):
        with _warnings.catch_warnings():
            _warnings.simplefilter("error")
            qss = style.chrome_qss()
        assert qss
        assert not re.search(r"@[a-z_]+", qss)
        fallback = style.render_qss(style._FALLBACK_QSS, style.chrome_tokens())
        assert len(qss) > len(fallback)

    def test_every_asset_token_is_a_known_token(self):
        used = set(style._TOKEN_RE.findall(self._asset_text()))
        assert used <= set(style.chrome_tokens())

    def test_every_chrome_key_is_a_token_and_in_the_asset_except_link(self):
        text = self._asset_text()
        tokens = style.chrome_tokens()
        for key in style.CHROME:
            assert key in tokens, key
            if key == "link":
                continue
            assert f"@{key}" in text, key

    def test_tokens_track_chrome_and_metrics_overrides(self, tmp_path, restore_style):
        sheet = tmp_path / "style.toml"
        sheet.write_text(
            '[chrome]\nwindow = "#123456"\n[metrics]\nchrome_padding = 9.0\n',
            encoding="utf-8",
        )
        assert style.load_stylesheet(sheet) == 2
        tokens = style.chrome_tokens()
        assert tokens["window"] == "#123456"
        assert tokens["chrome_padding"] == "9px"

    def test_missing_asset_warns_and_falls_back(self, monkeypatch):
        def _boom():
            raise FileNotFoundError("no chrome.qss")

        monkeypatch.setattr(style, "_read_chrome_template", _boom)
        with pytest.warns(UserWarning):
            qss = style.chrome_qss()
        assert "QToolTip" in qss
        assert not re.search(r"@[a-z_]+", qss)

    def test_menu_button_pad_r_is_derived_from_its_three_metrics(self):
        tokens = style.chrome_tokens()
        expected = (
            int(style.METRICS["button_pad_h"])
            + int(style.METRICS["spin_arrow_w"])
            + int(style.METRICS["chrome_padding"])
        )
        assert tokens["menu_button_pad_r"] == f"{expected}px"

    def test_metric_tokens_end_in_px_and_field_content_h_matches_derivation(
        self,
    ):
        tokens = style.chrome_tokens()
        for key in style._METRIC_QSS_TOKENS:
            assert tokens[key].endswith("px"), key
        assert tokens["field_content_h"].endswith("px")
        expected = max(
            0,
            int(style.METRICS["field_min_h"])
            - 2 * int(style.METRICS["field_pad_v"])
            - 2 * int(style.METRICS["chrome_border_px"]),
        )
        assert tokens["field_content_h"] == f"{expected}px"


class TestChromeWiringPin:
    """Pins the QSS-migration wiring: no per-widget ``setStyleSheet``
    outside ``style.py``'s own ``app.setStyleSheet(chrome_qss())``, and
    the dynamic-property-driven widgets set their Qt flags."""

    _VIEWS_ROOT = Path(__file__).resolve().parents[1] / "views"

    def test_no_setstylesheet_outside_style_py(self):
        offenders = []
        for path in sorted(self._VIEWS_ROOT.rglob("*.py")):
            if path.name == "style.py":
                continue
            if "setStyleSheet(" in path.read_text(encoding="utf-8"):
                offenders.append(str(path.relative_to(self._VIEWS_ROOT)))
        assert not offenders, offenders

    def test_style_py_setstylesheet_is_only_app_setstylesheet(self):
        text = (self._VIEWS_ROOT / "style.py").read_text(encoding="utf-8")
        calls = re.findall(r"[\w.]*\.setStyleSheet\(", text)
        assert calls == ["app.setStyleSheet("]

    def test_panes_collapsible_button_is_auto_raise(self):
        text = (self._VIEWS_ROOT / "panes.py").read_text(encoding="utf-8")
        assert "setAutoRaise(True)" in text

    def test_palette_quick_add_is_styled_background(self):
        text = (self._VIEWS_ROOT / "palette.py").read_text(encoding="utf-8")
        assert "WA_StyledBackground" in text


class TestIconGlyphs:
    def test_lock_glyph_present(self):
        assert style.ICON_GLYPHS["lock"]
        assert style.icon_glyph("lock") == style.ICON_GLYPHS["lock"]

    def test_reset_glyph_present(self):
        assert style.ICON_GLYPHS["reset"]
        assert style.icon_glyph("reset") == style.ICON_GLYPHS["reset"]

    def test_pick_glyph_present(self):
        """The parameter pane's pickable-row button glyph, not a
        hardcoded ``"⌖"`` literal in ``panes.py``."""
        assert style.ICON_GLYPHS["pick"] == "⌖"
        assert style.icon_glyph("pick") == "⌖"

    def test_unknown_falls_back(self):
        assert style.icon_glyph("bogus") == "?"

    def test_derived_text_color_present(self):
        from PySide6.QtGui import QColor

        assert QColor(style.CANVAS_COLORS["derived_text"]).isValid()

    def test_icon_glyphs_override(self, tmp_path, restore_style):
        sheet = tmp_path / "style.toml"
        sheet.write_text('[icon_glyphs]\nlock = "L"\n', encoding="utf-8")
        assert style.load_stylesheet(sheet) == 1
        assert style.icon_glyph("lock") == "L"


class TestFamilyBand:
    def test_family_colors_cover_families(self):
        from _pva.base.registries import FAMILIES

        assert set(style.FAMILY_COLORS) == set(FAMILIES)

    def test_title_color_keys_on_family(self):
        from PySide6.QtGui import QColor

        # One registered type per family resolves to its family hue.
        cases = {
            "Filter Points": "functions",
            "Plot": "leaves",
        }
        for type_name, family in cases.items():
            color = style.title_color(type_name)
            assert color.name() == QColor(style.FAMILY_COLORS[family]).name()

    def test_title_color_unregistered_falls_back(self):
        from PySide6.QtGui import QColor

        color = style.title_color("NoSuchNodeType")
        assert color.name() == QColor(style.DEFAULT_TITLE_COLOR).name()

    def test_title_color_selected_variant_differs(self):
        base = style.title_color("Plot")
        selected = style.title_color("Plot", selected=True)
        assert base.name() != selected.name()


# -----------------------------------------------------------------------------
# stylesheet loading
# -----------------------------------------------------------------------------


class TestStylesheet:
    def test_missing_file_applies_nothing(self, tmp_path):
        assert style.load_stylesheet(tmp_path / "absent.toml") == 0

    def test_overrides_apply(self, tmp_path, restore_style):
        sheet = tmp_path / "style.toml"
        sheet.write_text(
            '[family_colors]\nfunctions = "#101010"\n[colors]\nselection = "#202020"\n',
            encoding="utf-8",
        )
        assert style.load_stylesheet(sheet) == 2
        assert style.FAMILY_COLORS["functions"] == "#101010"
        assert style.SELECTION_COLOR == "#202020"
        # The resolver reflects the override immediately.
        assert style.title_color("Filter Points").name() == "#101010"

    def test_unknown_and_invalid_entries_skip_with_warning(
        self, tmp_path, restore_style
    ):
        sheet = tmp_path / "style.toml"
        sheet.write_text(
            '[family_colors]\nfunctionz = "#101010"\n'
            'functions = "not-a-color"\n'
            '[nonsense]\nfoo = "#303030"\n',
            encoding="utf-8",
        )
        before = dict(style.FAMILY_COLORS)
        with pytest.warns(UserWarning):
            assert style.load_stylesheet(sheet) == 0
        assert before == style.FAMILY_COLORS

    def test_malformed_toml_applies_nothing(self, tmp_path):
        sheet = tmp_path / "style.toml"
        sheet.write_text("[family_colors\noops", encoding="utf-8")
        with pytest.warns(UserWarning, match="not readable"):
            assert style.load_stylesheet(sheet) == 0

    def test_default_stylesheet_round_trips(self, tmp_path, restore_style):
        sheet = tmp_path / "style.toml"
        written = style.write_default_stylesheet(sheet)
        assert written == sheet
        # Computed from the tables themselves (not hardcoded) -- the
        # template can never drift from the schema.
        expected = sum(len(t) for t in style._SCHEMA.values()) + len(
            style._SCALAR_SCHEMA
        )
        # Every written key is recognized and valid -- no warnings.
        with _warnings.catch_warnings():
            _warnings.simplefilter("error")
            assert style.load_stylesheet(sheet) == expected

    def test_default_stylesheet_keeps_existing(self, tmp_path):
        sheet = tmp_path / "style.toml"
        sheet.write_text("# mine\n", encoding="utf-8")
        assert style.write_default_stylesheet(sheet) == sheet
        assert sheet.read_text(encoding="utf-8") == "# mine\n"

    def test_badge_glyphs_override(self, tmp_path, restore_style):
        sheet = tmp_path / "style.toml"
        sheet.write_text('[badge_glyphs]\nclean = "OK"\nerror = 5\n', encoding="utf-8")
        with pytest.warns(UserWarning, match="badge_glyphs.error"):
            assert style.load_stylesheet(sheet) == 1
        assert style.state_glyph("clean") == "OK"
        assert style.state_glyph("error") == "✗"

    def test_validation_rules_survive_repeated_loads(self, tmp_path, restore_style):
        """Rules key off the shipped defaults, not the live values: a
        terminal_family override that happens to parse as a color must
        not make the key start demanding colors on the next load."""
        first = tmp_path / "first.toml"
        first.write_text('[fonts]\nterminal_family = "Ivory"\n', encoding="utf-8")
        assert style.load_stylesheet(first) == 1
        second = tmp_path / "second.toml"
        second.write_text(
            '[fonts]\nterminal_family = "Iosevka Custom"\n',
            encoding="utf-8",
        )
        assert style.load_stylesheet(second) == 1
        assert style.FONTS["terminal_family"] == "Iosevka Custom"

    def test_new_sections_apply(self, tmp_path, restore_style):
        """Every new table (metrics/fonts/canvas_colors/edges/feedback/
        app) applies through the same loader as the color tables."""
        sheet = tmp_path / "style.toml"
        sheet.write_text(
            "[metrics]\n"
            "node_width = 240.0\n"
            "[fonts]\n"
            "port_label_size = 9.0\n"
            "[canvas_colors]\n"
            'card_fill = "#101010"\n'
            "[edges]\n"
            "data_width = 3.0\n"
            "[feedback]\n"
            "flash_ms = 500\n"
            "[app]\n"
            "zoom_step = 1.2\n",
            encoding="utf-8",
        )
        assert style.load_stylesheet(sheet) == 6
        assert style.METRICS["node_width"] == 240.0
        assert style.FONTS["port_label_size"] == 9.0
        assert style.CANVAS_COLORS["card_fill"] == "#101010"
        assert style.EDGE_STYLES["data_width"] == 3.0
        assert style.FEEDBACK["flash_ms"] == 500
        assert style.APP["zoom_step"] == 1.2

    def test_type_validation_per_key(self, tmp_path, restore_style):
        """A bool for a numeric key, a number for a color key, and a
        non-color string for a color key all warn and skip; an
        arbitrary string still applies to a non-color string key
        (``terminal_family``); one bad key does not abort the rest of
        the file."""
        sheet = tmp_path / "style.toml"
        sheet.write_text(
            "[fonts]\n"
            "title_bold = 1\n"  # bool key, given a number
            'terminal_family = "Courier"\n'  # non-color string: any str
            "[metrics]\n"
            "node_width = true\n"  # numeric key, given a bool
            "[canvas_colors]\n"
            "card_fill = 5\n"  # color key, given a number
            'card_border = "not-a-color"\n',  # color key, invalid color
            encoding="utf-8",
        )
        before_metrics = dict(style.METRICS)
        before_colors = dict(style.CANVAS_COLORS)
        with pytest.warns(UserWarning):
            applied = style.load_stylesheet(sheet)
        assert applied == 1
        assert style.FONTS["terminal_family"] == "Courier"
        assert style.FONTS["title_bold"] is True  # unchanged (still bool)
        assert before_metrics == style.METRICS
        assert before_colors == style.CANVAS_COLORS


class TestLiveStyleEditing:
    """Settings window Style page: ``style_default`` / ``style_value`` /
    ``set_style_value`` / ``save_stylesheet`` / ``reset_style_defaults``
    -- the pure half ``views/style_page.py``'s ``StylePage`` builds
    on."""

    def test_set_style_value_writes_a_table_key(self, restore_style):
        style.set_style_value("metrics", "pad", 99.0)
        assert style.METRICS["pad"] == 99.0

    def test_set_style_value_writes_the_colors_global(self, restore_style):
        style.set_style_value("colors", "selection", "#abcdef")
        assert style.SELECTION_COLOR == "#abcdef"

    def test_set_style_value_invalidates_resolved_pens(self, restore_style):
        first = style.resolved_pens()
        style.set_style_value("canvas_colors", "card_border", "#ff00ff")
        second = style.resolved_pens()
        assert second is not first
        assert second.card_border.color().name() == "#ff00ff"

    def test_set_style_value_invalidates_resolved_fonts(self, restore_style):
        first = style.resolved_fonts()
        style.set_style_value("fonts", "sticky_body_size", 33.0)
        second = style.resolved_fonts()
        assert second is not first
        assert second.sticky_body.pointSizeF() == 33.0

    def test_set_style_value_rejects_wrong_type(self, restore_style):
        with pytest.raises(ValidationError):
            style.set_style_value("metrics", "pad", "nope")

    def test_reset_style_defaults_returns_exactly_the_changed_triples(
        self, restore_style
    ):
        style.METRICS["pad"] = 999.0
        style.SELECTION_COLOR = "#111111"
        untouched = style.METRICS["title_h"]

        changed = style.reset_style_defaults()

        keys = {(section, key) for section, key, _new in changed}
        assert ("metrics", "pad") in keys
        assert ("colors", "selection") in keys
        assert ("metrics", "title_h") not in keys  # already at default
        assert style.METRICS["pad"] == style._DEFAULTS["metrics"]["pad"]
        assert style._SCALAR_DEFAULTS["selection"] == style.SELECTION_COLOR
        assert style.METRICS["title_h"] == untouched

    def test_reset_style_defaults_no_changes_returns_empty(self, restore_style):
        assert style.reset_style_defaults() == []

    def test_validate_style_value_raises_on_wrong_type_and_writes_nothing(
        self, restore_style
    ):
        before = style.METRICS["pad"]
        with pytest.raises(ValidationError):
            style.validate_style_value("metrics", "pad", "nope")
        assert style.METRICS["pad"] == before

    def test_validate_style_value_raises_on_unknown_key_and_writes_nothing(
        self, restore_style
    ):
        with pytest.raises(ValidationError):
            style.validate_style_value("metrics", "no_such_key", 1.0)
        assert "no_such_key" not in style.METRICS

    def test_validate_style_value_ok_writes_nothing(self, restore_style):
        before = style.METRICS["pad"]
        style.validate_style_value("metrics", "pad", 12345.0)
        assert style.METRICS["pad"] == before  # unchanged -- validate never writes

    def test_style_default_diff_lists_exactly_the_changed_keys_without_writing(
        self, restore_style
    ):
        style.METRICS["pad"] = 999.0
        style.SELECTION_COLOR = "#111111"
        untouched = style.METRICS["title_h"]

        diff = style.style_default_diff()

        keys = {(section, key) for section, key, _default in diff}
        assert ("metrics", "pad") in keys
        assert ("colors", "selection") in keys
        assert ("metrics", "title_h") not in keys  # already at default
        # Non-mutating: the live values are untouched by the diff call.
        assert style.METRICS["pad"] == 999.0
        assert style.SELECTION_COLOR == "#111111"
        assert style.METRICS["title_h"] == untouched

    def test_style_default_diff_no_changes_returns_empty(self, restore_style):
        assert style.style_default_diff() == []

    def test_reset_style_defaults_matches_style_default_diff_before_reset(
        self, restore_style
    ):
        style.METRICS["pad"] = 999.0
        diff = style.style_default_diff()
        changed = style.reset_style_defaults()
        assert changed == diff

    def test_save_stylesheet_round_trips_a_changed_value(
        self, tmp_path, restore_style
    ):
        sheet = tmp_path / "style.toml"
        style.METRICS["pad"] = 123.5
        written = style.save_stylesheet(sheet)
        assert written == sheet

        style.METRICS["pad"] = 8.0  # reset the live table by hand
        applied = style.load_stylesheet(sheet)
        assert applied > 0
        assert style.METRICS["pad"] == 123.5


class TestNewStylesheetKeys:
    """The styling-literal fixes added ``[metrics]``
    ``pick_button_width``/``multichoice_max_h``/``float_decimals``/
    ``port_ring_inset``/``chrome_padding``/``chrome_padding_wide``/
    ``chrome_radius``/``scalar_bar_x``/``scalar_bar_y0``/
    ``scalar_bar_dy``/``edge_tangent`` and ``[fonts]``
    ``header_bold``/``note_italic`` -- present in the live default
    tables and round-tripping through the shipped TOML generator.

    The ``chrome.qss`` asset added eleven more ``[metrics]``
    keys (``field_min_h``/``field_pad_v``/``field_pad_h``/
    ``form_row_spacing``/``form_label_spacing``/``pane_margin``/
    ``button_pad_h``/``menu_item_pad_v``/``menu_item_pad_h``/
    ``indicator_size``/``scrollbar_size``) and retired ``form_margin``
    (replaced by ``pane_margin``).
    """

    _NEW_METRICS = (
        "pick_button_width",
        "multichoice_max_h",
        "multichoice_max_rows",
        "float_decimals",
        "port_ring_inset",
        "chrome_padding",
        "chrome_padding_wide",
        "chrome_radius",
        "menu_radius",
        "chrome_border_px",
        "chrome_lighten",
        "scalar_bar_x",
        "scalar_bar_y0",
        "scalar_bar_dy",
        "edge_tangent",
        "field_min_h",
        "field_pad_v",
        "field_pad_h",
        "form_row_spacing",
        "form_label_spacing",
        "pane_margin",
        "button_pad_h",
        "menu_item_pad_v",
        "menu_item_pad_h",
        "indicator_size",
        "scrollbar_size",
        "swatch_size",
        "field_chars",
        "combo_chars",
    )
    _NEW_FONTS = ("header_bold", "note_italic", "param_label_size")

    def test_new_keys_present_in_live_tables(self):
        for key in self._NEW_METRICS:
            assert key in style.METRICS, key
        for key in self._NEW_FONTS:
            assert key in style.FONTS, key

    def test_form_margin_retired(self):
        assert "form_margin" not in style.METRICS

    def test_port_label_width_keys_retired(self):
        """Painted port labels are gone (SCHEMA, "Node representation";
        hover tooltips replace them) -- their width metrics are
        retired.  ``group_card_width`` and the ``port_label`` font
        stay."""
        assert "port_label_width" not in style.METRICS
        assert "group_label_width" not in style.METRICS
        assert "group_card_width" in style.METRICS
        assert style.canvas_font("port_label") is not None

    def test_new_keys_present_in_shipped_default_toml(self, tmp_path):
        sheet = tmp_path / "style.toml"
        written = style.write_default_stylesheet(sheet)
        assert written == sheet
        text = sheet.read_text(encoding="utf-8")
        for key in self._NEW_METRICS + self._NEW_FONTS:
            assert f"{key} = " in text, key
        assert "form_margin = " not in text

    def test_new_metrics_keys_are_overridable(self, tmp_path, restore_style):
        sheet = tmp_path / "style.toml"
        sheet.write_text(
            "[metrics]\npane_margin = 12.0\nedge_tangent = 0.75\n"
            "[fonts]\nheader_bold = false\n",
            encoding="utf-8",
        )
        assert style.load_stylesheet(sheet) == 3
        assert style.METRICS["pane_margin"] == 12.0
        assert style.METRICS["edge_tangent"] == 0.75
        assert style.FONTS["header_bold"] is False

    def test_form_margin_in_toml_warns_unknown_key(self, tmp_path, restore_style):
        sheet = tmp_path / "style.toml"
        sheet.write_text("[metrics]\nform_margin = 12.0\n", encoding="utf-8")
        with pytest.warns(UserWarning, match="form_margin"):
            assert style.load_stylesheet(sheet) == 0


class TestStickyNoteTokens:
    """SCHEMA, "Notes": the ``sticky_*`` metrics/fonts/colors and
    ``Z_NOTE``."""

    _NEW_METRICS = (
        "sticky_width",
        "sticky_title_h",
        "sticky_pad",
        "sticky_radius",
        "sticky_border_width",
        "sticky_body_min_h",
        "sticky_icon_radius",
        "sticky_icon_offset",
        "sticky_popup_gap",
        "sticky_icon_border_width",
    )
    _NEW_FONTS = (
        "sticky_title_size",
        "sticky_title_bold",
        "sticky_body_size",
        "sticky_icon_size",
    )
    _NEW_CANVAS_COLORS = (
        "sticky_fill",
        "sticky_title_fill",
        "sticky_border",
        "sticky_text",
        "sticky_title_text",
        "sticky_icon_fill",
        "sticky_icon_border",
        "sticky_icon_glyph",
    )

    def test_new_keys_present_in_live_tables(self):
        for key in self._NEW_METRICS:
            assert key in style.METRICS, key
        for key in self._NEW_FONTS:
            assert key in style.FONTS, key
        for key in self._NEW_CANVAS_COLORS:
            assert key in style.CANVAS_COLORS, key

    def test_new_keys_present_in_shipped_default_toml(self, tmp_path):
        sheet = tmp_path / "style.toml"
        written = style.write_default_stylesheet(sheet)
        assert written == sheet
        text = sheet.read_text(encoding="utf-8")
        for key in self._NEW_METRICS + self._NEW_FONTS + self._NEW_CANVAS_COLORS:
            assert f"{key} = " in text, key

    def test_sticky_fonts_resolve(self):
        from PySide6.QtGui import QColor

        fonts = style.resolved_fonts()
        # sticky_title_size is 0 (platform default point size); only its
        # bold flag is applied.
        assert fonts.sticky_title.bold() is True
        # sticky_body has no bold key (_FONT_ROLES["sticky_body"] pairs
        # it with None) -- only its point size is applied.
        assert fonts.sticky_body.pointSizeF() == style.FONTS["sticky_body_size"]
        pens = style.resolved_pens()
        assert pens.sticky_border.color() == QColor(
            style.CANVAS_COLORS["sticky_border"]
        )
        assert pens.sticky_border.widthF() == style.METRICS["sticky_border_width"]

    def test_z_note_constant_ordering(self):
        assert style.Z_NODE < style.Z_NOTE < style.Z_GHOST


class TestGroupFillOpacity:
    """SCHEMA, "Groups" -- Stacking order: the expanded
    ``GroupBoxItem``'s translucent fill token -- edges revert to the
    constant ``Z_EDGE`` beneath everything, so the box itself goes
    translucent to keep one crossing under it visible."""

    def test_new_key_present_in_live_table(self):
        assert "group_fill_opacity" in style.METRICS

    def test_new_key_present_in_shipped_default_toml(self, tmp_path):
        sheet = tmp_path / "style.toml"
        written = style.write_default_stylesheet(sheet)
        assert written == sheet
        text = sheet.read_text(encoding="utf-8")
        assert "group_fill_opacity = " in text

    def test_value_is_a_fraction(self):
        assert 0.0 <= style.METRICS["group_fill_opacity"] <= 1.0


class TestSettingsWindowMinimumSizeKeys:
    """The Settings window's minimum size (``views/settings.py``'s
    ``SettingsDialog``): each page's content sits in its own scroll
    area, so the window can shrink well below ``settings_width``/
    ``settings_height`` and still reach every row."""

    _NEW_APP = ("settings_min_width", "settings_min_height")

    def test_new_keys_present_in_live_table(self):
        for key in self._NEW_APP:
            assert key in style.APP, key

    def test_new_keys_present_in_shipped_default_toml(self, tmp_path):
        sheet = tmp_path / "style.toml"
        written = style.write_default_stylesheet(sheet)
        assert written == sheet
        text = sheet.read_text(encoding="utf-8")
        for key in self._NEW_APP:
            assert f"{key} = " in text, key

    def test_minimum_size_is_no_larger_than_the_initial_size(self):
        assert int(style.APP["settings_min_width"]) <= int(style.APP["settings_width"])
        assert int(style.APP["settings_min_height"]) <= int(
            style.APP["settings_height"]
        )


class TestCompactFieldsAndLowerSplitterKeys:
    """Compact-field metrics (``field_chars``/``combo_chars``,
    :func:`~_pva.views.style.compact_field_width` /
    :func:`~_pva.views.style.compact_combo`) and the lower-strip
    splitter's initial sizes (``parameter_split``/``terminal_split``/
    ``metrics_split``)."""

    _NEW_METRICS = ("field_chars", "combo_chars")
    _NEW_APP = ("parameter_split", "terminal_split", "metrics_split")

    def test_new_keys_present_in_live_tables(self):
        for key in self._NEW_METRICS:
            assert key in style.METRICS, key
        for key in self._NEW_APP:
            assert key in style.APP, key

    def test_splitter_sizes_sum_to_window_width(self):
        assert sum(int(style.APP[key]) for key in self._NEW_APP) == int(
            style.APP["window_width"]
        )

    def test_new_keys_present_in_shipped_default_toml(self, tmp_path):
        sheet = tmp_path / "style.toml"
        written = style.write_default_stylesheet(sheet)
        assert written == sheet
        text = sheet.read_text(encoding="utf-8")
        for key in self._NEW_METRICS + self._NEW_APP:
            assert f"{key} = " in text, key

    def test_chrome_qss_carries_the_pane_header_and_tab_roles(self):
        """The pane title bar rule; the tab rule covers every
        main-window tab bar (docked panes' own tab groups) -- there is
        no separate ``pane_tabs``-scoped rule."""
        rendered = style.chrome_qss()
        assert '[role="pane_header"]' in rendered
        assert "QMainWindow > QTabBar::tab" in rendered
        assert "pane_tabs" not in rendered

    def test_upper_split_retired(self, tmp_path):
        """The central widget (the canvas/viewport splitter) takes the
        whole window above the dockable bottom panes, so
        ``upper_split`` has no meaning."""
        assert "upper_split" not in style.APP
        sheet = tmp_path / "style.toml"
        style.write_default_stylesheet(sheet)
        text = sheet.read_text(encoding="utf-8")
        assert "upper_split" not in text

    def test_pane_header_pad_key_and_token(self, tmp_path, restore_style):
        """The lower-strip title bars' padding is its own
        ``[metrics] pane_header_pad`` token (both the ``PaneHeader``
        rule and the tabbed pane's tab rule), and the title font's
        point size is ``[fonts] header_size``."""
        assert "pane_header_pad" in style.METRICS
        assert "pane_header_pad" in style._METRIC_QSS_TOKENS
        assert "header_size" in style.FONTS
        assert "@pane_header_pad" in style._FALLBACK_QSS
        asset = Path(style.__file__).with_name("chrome.qss").read_text(encoding="utf-8")
        assert asset.count("@pane_header_pad") == 1
        sheet = tmp_path / "style.toml"
        assert style.write_default_stylesheet(sheet) == sheet
        text = sheet.read_text(encoding="utf-8")
        assert "pane_header_pad = " in text
        assert "header_size = " in text
        sheet.write_text(
            "[metrics]\npane_header_pad = 11.0\n[fonts]\nheader_size = 9.0\n",
            encoding="utf-8",
        )
        assert style.load_stylesheet(sheet) == 2
        assert style.chrome_tokens()["pane_header_pad"] == "11px"
        assert style.canvas_font("header").pointSizeF() == 9.0

    def test_param_card_pad_and_gap_keys_and_token(self, tmp_path, restore_style):
        """The parameter pane's card padding is its own
        ``[metrics] param_card_pad`` token (mirroring
        ``macro_card_pad``); ``param_card_gap`` stays a plain METRICS
        entry (Python-side card-list spacing only, like
        ``macro_card_gap`` -- never referenced from chrome.qss)."""
        assert "param_card_pad" in style.METRICS
        assert "param_card_gap" in style.METRICS
        # param_card_pad is 12: _ParamCard.body's layout margins are
        # zero, so this token is the card's sole inset (no Fusion
        # default stacking on top of it).
        assert style.METRICS["param_card_pad"] == 12.0
        assert "param_card_pad" in style._METRIC_QSS_TOKENS
        assert "param_card_gap" not in style._METRIC_QSS_TOKENS
        asset = Path(style.__file__).with_name("chrome.qss").read_text(encoding="utf-8")
        # Twice: the ordinary param card, and the catalog-port card
        # (SCHEMA § parameter ports; role ``param_port_card``) -- same
        # padding, a stronger border token instead.
        assert asset.count("@param_card_pad") == 2
        assert 'QFrame[role="param_card"]' in asset
        assert 'QFrame[role="param_port_card"]' in asset
        assert 'QLabel[role="param_card_title"]' in asset
        sheet = tmp_path / "style.toml"
        assert style.write_default_stylesheet(sheet) == sheet
        text = sheet.read_text(encoding="utf-8")
        assert "param_card_pad = " in text
        assert "param_card_gap = " in text
        sheet.write_text(
            "[metrics]\nparam_card_pad = 12.0\n", encoding="utf-8"
        )
        assert style.load_stylesheet(sheet) == 1
        assert style.chrome_tokens()["param_card_pad"] == "12px"

    def test_compact_field_width_matches_the_formula(self, offscreen_qapp):
        import math

        from PySide6.QtGui import QFont, QFontMetrics

        fm = QFontMetrics(QFont())
        expected = math.ceil(
            fm.horizontalAdvance("0") * float(style.METRICS["field_chars"])
            + float(style.METRICS["indicator_size"])
            + 2 * float(style.METRICS["field_pad_h"])
            + 2 * float(style.METRICS["chrome_border_px"])
        )
        assert style.compact_field_width(fm) == expected


class TestCardListMinRows:
    """``card_list_min_rows`` (SCHEMA, growing "multi-add" lists --
    ``DriverCardList``/``MacroCardList``/the STRLIST editor's list) and
    its two height helpers, :func:`~_pva.views.style.
    card_list_min_height` / :func:`~_pva.views.style.list_min_height`."""

    def test_new_key_present_in_live_table(self):
        assert "card_list_min_rows" in style.METRICS

    def test_new_key_present_in_shipped_default_toml(self, tmp_path):
        sheet = tmp_path / "style.toml"
        written = style.write_default_stylesheet(sheet)
        assert written == sheet
        text = sheet.read_text(encoding="utf-8")
        assert "card_list_min_rows = " in text

    def test_card_list_min_height_matches_the_formula(self, offscreen_qapp):
        import math

        from PySide6.QtGui import QFont, QFontMetrics

        fm = QFontMetrics(QFont())
        rows = float(style.METRICS["card_list_min_rows"])
        expected = math.ceil(
            rows
            * (
                2 * fm.height()
                + 2 * float(style.METRICS["macro_card_pad"])
                + float(style.METRICS["macro_card_gap"])
            )
        )
        assert style.card_list_min_height(fm) == expected

    def test_list_min_height_matches_the_formula(self, offscreen_qapp):
        import math

        from PySide6.QtGui import QFont, QFontMetrics

        fm = QFontMetrics(QFont())
        expected = math.ceil(
            float(style.METRICS["card_list_min_rows"])
            * float(style.METRICS["combo_row_h"])
        )
        assert style.list_min_height(fm) == expected

    def test_list_fit_height_matches_the_formula(self, offscreen_qapp):
        from PySide6.QtWidgets import QListWidget

        listw = QListWidget()
        rows = 5
        row_h = max(listw.sizeHintForRow(0), listw.fontMetrics().height())
        expected = rows * row_h + 2 * listw.frameWidth()
        assert style.list_fit_height(listw, rows) == expected


class TestChevronToggleAndPlusDotStyleKeys:
    """The payload-chevron toggle strip has no ``expand_size`` metric
    and has its own metric keys; the Plotter's events output dot (no
    separate "+" dot) keeps its own distinguishing fill color key,
    ``event_port``, with no dedicated size/inset metrics or glyph pen
    of its own (it is an ordinary
    :class:`~_pva.views.canvas.node_item.PortDot`)."""

    _NEW_METRICS = (
        "chevron_size",
        "toggle_h",
        "payload_gap",
        "component_gap",
    )

    def test_expand_size_retired(self):
        assert "expand_size" not in style.METRICS

    def test_footer_h_retired(self, tmp_path):
        # The toggle strip (SCHEMA, "Node representation") carries no
        # ``footer_h`` compat key end to end.
        assert "footer_h" not in style.METRICS
        sheet = tmp_path / "style.toml"
        style.write_default_stylesheet(sheet)
        text = sheet.read_text(encoding="utf-8")
        assert "footer_h = " not in text

    def test_new_metrics_present(self):
        for key in self._NEW_METRICS:
            assert key in style.METRICS, key

    def test_event_plus_metrics_retired(self):
        # The events dot is an ordinary PortDot, with no dedicated "+"
        # dot size/inset metrics.
        assert "event_plus_size" not in style.METRICS
        assert "event_plus_inset" not in style.METRICS

    def test_event_port_color_present(self):
        assert "event_port" in style.CANVAS_COLORS

    def test_event_plus_glyph_pen_retired(self):
        pens = style.resolved_pens()
        assert not hasattr(pens, "event_plus_glyph")

    def test_new_keys_present_in_shipped_default_toml(self, tmp_path):
        sheet = tmp_path / "style.toml"
        written = style.write_default_stylesheet(sheet)
        assert written == sheet
        text = sheet.read_text(encoding="utf-8")
        for key in self._NEW_METRICS:
            assert f"{key} = " in text, key
        assert "event_port = " in text
        assert "event_plus = " not in text
        assert "expand_size = " not in text


class TestCacheToggleStyleKeys:
    """The card's cache-override radio + cached-payload dot (SCHEMA,
    "Node representation (graphical)") get their own metric/color keys
    and resolved pens (mirrors
    ``TestChevronToggleAndPlusDotStyleKeys`` above)."""

    _NEW_METRICS = (
        "cache_toggle_size",
        "cache_toggle_inset",
        "cache_toggle_dot_scale",
        "cache_mark_size",
        "cache_mark_gap",
        "cache_toggle_ring_width",
    )
    _NEW_COLORS = (
        "cache_ring",
        "cache_ring_active",
        "cache_ring_pinned",
        "cache_mark",
    )

    def test_new_metrics_present(self):
        for key in self._NEW_METRICS:
            assert key in style.METRICS, key

    def test_new_colors_present(self):
        for key in self._NEW_COLORS:
            assert key in style.CANVAS_COLORS, key

    def test_ring_pens_resolved(self):
        pens = style.resolved_pens()
        assert pens.cache_ring.color().name() == style.CANVAS_COLORS["cache_ring"]
        assert (
            pens.cache_ring_active.color().name()
            == style.CANVAS_COLORS["cache_ring_active"]
        )
        assert (
            pens.cache_ring_pinned.color().name()
            == style.CANVAS_COLORS["cache_ring_pinned"]
        )

    def test_new_keys_present_in_shipped_default_toml(self, tmp_path):
        sheet = tmp_path / "style.toml"
        written = style.write_default_stylesheet(sheet)
        assert written == sheet
        text = sheet.read_text(encoding="utf-8")
        for key in self._NEW_METRICS:
            assert f"{key} = " in text, key
        for key in self._NEW_COLORS:
            assert f"{key} = " in text, key


class TestResolvedPensFontsCache:
    """:func:`~_pva.views.style.resolved_pens` /
    :func:`~_pva.views.style.resolved_fonts` build once and are reused
    across every paint until :func:`~_pva.views.style.load_stylesheet`
    invalidates the cache."""

    def test_resolved_pens_built_once_across_n_calls(self, monkeypatch, restore_style):
        calls = {"n": 0}
        real_build = style._build_pens

        def counting_build():
            calls["n"] += 1
            return real_build()

        monkeypatch.setattr(style, "_build_pens", counting_build)
        style._resolved.pens = None  # force a rebuild on first call below
        first = style.resolved_pens()
        for _ in range(10):  # simulate N repaints
            assert style.resolved_pens() is first
        assert calls["n"] == 1

    def test_resolved_fonts_built_once_across_n_calls(self, monkeypatch, restore_style):
        calls = {"n": 0}
        real_build = style._build_fonts

        def counting_build():
            calls["n"] += 1
            return real_build()

        monkeypatch.setattr(style, "_build_fonts", counting_build)
        style._resolved.fonts = None
        first = style.resolved_fonts()
        for _ in range(10):
            assert style.resolved_fonts() is first
        assert calls["n"] == 1

    def test_load_stylesheet_invalidates_the_cache(self, tmp_path, restore_style):
        first = style.resolved_pens()
        sheet = tmp_path / "style.toml"
        sheet.write_text('[canvas_colors]\ncard_border = "#ff00ff"\n', encoding="utf-8")
        style.load_stylesheet(sheet)
        second = style.resolved_pens()
        assert second is not first
        assert second.card_border.color().name() == "#ff00ff"


# -----------------------------------------------------------------------------
# No hardcoded style literals remain in views/
# -----------------------------------------------------------------------------


class TestNoHardcodedStyleLiterals:
    """Every visual literal lives in ``style.toml`` + the ``style.py``
    tables, never hardcoded at the call site.  A static
    grep over ``_pva/views/`` for the specific call shapes
    flagged (``setContentsMargins`` / ``setFixedWidth`` /
    ``setMaximumHeight`` / ``setDecimals``): a plain all-zero margins
    tuple (``(0, 0, 0, 0)``, the ordinary "no margin" Qt idiom) is
    exempt -- it is structural, not a style choice; any other numeric
    literal argument is not."""

    _CALL = re.compile(
        r"\.(setContentsMargins|setFixedWidth|setMaximumHeight|setDecimals"
        r"|setSpacing|setHorizontalSpacing|setVerticalSpacing"
        r"|setMinimumHeight|setMinimumWidth)"
        r"\(([^)]*)\)"
    )
    _NUMERIC = re.compile(r"^-?\d+(\.\d+)?$")

    def test_no_literal_numeric_arguments_remain(self):
        views_root = Path(__file__).resolve().parents[1] / "views"
        offenders: list[str] = []
        for path in sorted(views_root.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            for match in self._CALL.finditer(text):
                method, raw_args = match.group(1), match.group(2)
                tokens = [a.strip() for a in raw_args.split(",") if a.strip()]
                literal_tokens = [t for t in tokens if self._NUMERIC.match(t)]
                if not literal_tokens:
                    continue  # a variable / METRICS lookup, not a literal
                if all(float(t) == 0.0 for t in literal_tokens):
                    continue  # the plain "no margin" idiom
                offenders.append(
                    f"{path.relative_to(views_root)}: {method}({raw_args})"
                )
        assert not offenders, "hardcoded style literal(s):\n" + "\n".join(offenders)

    def test_no_hardcoded_set_bold_true_outside_style_py(self):
        """``font.setBold(True)`` hardcodes a bold flag that should
        come from a ``FONTS`` key (e.g. ``header_bold``, ``splash_
        title_bold``) instead -- ``style.py``'s own ``badge_font()`` is
        exempt (a badge glyph is always bold, not a style-table
        choice)."""
        views_root = Path(__file__).resolve().parents[1] / "views"
        offenders: list[str] = []
        for path in sorted(views_root.rglob("*.py")):
            if path.name == "style.py":
                continue
            for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if re.search(r"\.setBold\(\s*True\s*\)", line):
                    offenders.append(
                        f"{path.relative_to(views_root)}:{lineno}: {line.strip()}"
                    )
        assert not offenders, "hardcoded setBold(True):\n" + "\n".join(offenders)


# -----------------------------------------------------------------------------
# Splash + style refresh: new keys, contrast, painted shadows
# -----------------------------------------------------------------------------


class TestSplashStyleRefreshKeys:
    """New keys (grid, painted shadows, splash) exist in the live tables
    and round-trip through the shipped TOML generator."""

    _NEW_CANVAS_COLORS = ("title_icon", "grid_dot", "shadow")
    _NEW_METRICS = (
        "grid_spacing",
        "grid_dot_size",
        "grid_min_scale",
        "shadow_offset_x",
        "shadow_offset_y",
        "shadow_blur",
        "shadow_alpha",
        "shadow_layers",
        "splash_width",
        "splash_height",
        "splash_logo_size",
        "splash_pad",
    )
    _NEW_FONTS = (
        "splash_title_size",
        "splash_version_size",
        "splash_status_size",
        "splash_title_bold",
    )
    _NEW_APP = ("show_grid", "splash_tick_ms", "splash_hold_ms", "scroll_pans")

    def test_new_keys_present_in_live_tables(self):
        for key in self._NEW_CANVAS_COLORS:
            assert key in style.CANVAS_COLORS, key
        for key in self._NEW_METRICS:
            assert key in style.METRICS, key
        for key in self._NEW_FONTS:
            assert key in style.FONTS, key
        for key in self._NEW_APP:
            assert key in style.APP, key
        assert "splash_min_ms" not in style.APP

    def test_new_keys_present_in_shipped_default_toml(self, tmp_path):
        sheet = tmp_path / "style.toml"
        written = style.write_default_stylesheet(sheet)
        assert written == sheet
        text = sheet.read_text(encoding="utf-8")
        for key in (
            self._NEW_CANVAS_COLORS
            + self._NEW_METRICS
            + self._NEW_FONTS
            + self._NEW_APP
        ):
            assert f"{key} = " in text, key
        assert "splash_min_ms = " not in text


class TestFamilyBandContrastAgainstTitleIcon:
    """Every family band (and the unregistered-type default) must
    keep both the title text and the header icon legible."""

    def test_family_bands_and_default_meet_contrast(self):
        title_text = style.CANVAS_COLORS["title_text"]
        title_icon = style.CANVAS_COLORS["title_icon"]
        for name, band in {
            **style.FAMILY_COLORS,
            "__default__": style.DEFAULT_TITLE_COLOR,
        }.items():
            assert _contrast(band, title_text) >= 3.0, name
            assert _contrast(band, title_icon) >= 3.0, name


class TestPaletteHierarchy:
    """Chrome window < canvas background < card fill; the group box's
    recessed well stays darker than the canvas."""

    def test_window_darker_than_background_darker_than_card_fill(self):
        window = _luminance(style.CHROME["window"])
        background = _luminance(style.CANVAS_COLORS["background"])
        card_fill = _luminance(style.CANVAS_COLORS["card_fill"])
        assert window < background < card_fill

    def test_group_fill_darker_than_background(self):
        assert _luminance(style.CANVAS_COLORS["group_fill"]) < _luminance(
            style.CANVAS_COLORS["background"]
        )


class TestNewSurfaceLegibility:
    """Text/edges/icons stay legible on the lightened canvas and the
    steel-blue chrome highlight."""

    def test_caption_label_component_text_vs_card_fill(self):
        card_fill = style.CANVAS_COLORS["card_fill"]
        for key in ("caption_text", "label_text", "component_text"):
            assert _contrast(style.CANVAS_COLORS[key], card_fill) >= 4.5, key

    def test_edge_colors_and_port_outline_vs_background(self):
        background = style.CANVAS_COLORS["background"]
        for key in ("data_color", "component_color", "event_color"):
            assert _contrast(str(style.EDGE_STYLES[key]), background) >= 3.0, key
        assert _contrast(style.CANVAS_COLORS["port_outline"], background) >= 3.0

    def test_chrome_highlight_text_and_icon(self):
        highlight = style.CHROME["highlight"]
        assert _contrast(style.CHROME["highlight_text"], highlight) >= 4.5
        assert _contrast(style.CHROME["icon"], highlight) >= 3.0


class TestPaintCardShadow:
    """:func:`~_pva.views.style.paint_card_shadow` and
    :func:`~_pva.views.style.shadow_margin`."""

    def test_shadow_margin_equals_offset_plus_blur(self, restore_style):
        style.METRICS["shadow_offset_x"] = 2.0
        style.METRICS["shadow_offset_y"] = 5.0
        style.METRICS["shadow_blur"] = 10.0
        style.FEEDBACK["glow_radius"] = 0.0
        assert style.shadow_margin() == 15.0

    def test_shadow_margin_covers_the_glow_radius(self, restore_style):
        style.METRICS["shadow_offset_x"] = 0.0
        style.METRICS["shadow_offset_y"] = 0.0
        style.METRICS["shadow_blur"] = 4.0
        style.FEEDBACK["glow_radius"] = 20.0
        assert style.shadow_margin() == 20.0
        style.FEEDBACK["glow_radius"] = 2.0
        assert style.shadow_margin() == 4.0

    def test_glow_paints_outside_the_card_and_is_a_noop_at_level_zero(
        self, offscreen_qapp
    ):
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QColor, QImage, QPainter

        def render(level):
            image = QImage(120, 120, QImage.Format.Format_ARGB32)
            image.fill(QColor("#000000"))
            painter = QPainter(image)
            style.paint_card_glow(painter, QRectF(40, 40, 40, 40), 4.0, level)
            painter.end()
            return image

        blank = render(0.0)
        assert blank.pixelColor(36, 60) == QColor("#000000")
        lit = render(1.0)
        assert lit.pixelColor(36, 60).red() > 0  # inside the halo ring
        assert lit.pixelColor(2, 2) == QColor("#000000")  # beyond it
        dim = render(0.3)
        assert 0 < dim.pixelColor(36, 60).red() < lit.pixelColor(36, 60).red()

    def test_shadow_darkens_a_pixel_below_the_card(self, offscreen_qapp):
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QColor, QImage, QPainter

        background = style.CANVAS_COLORS["background"]
        image = QImage(120, 120, QImage.Format.Format_ARGB32)
        image.fill(QColor(background))
        painter = QPainter(image)
        try:
            card = QRectF(10, 10, 60, 40)
            style.paint_card_shadow(painter, card, style.METRICS["card_radius"])
        finally:
            painter.end()
        below = image.pixelColor(int(card.center().x()), int(card.bottom()) + 2)
        assert _luminance(below.name()) < _luminance(background)

    def test_zero_layers_paints_nothing(self, offscreen_qapp, restore_style):
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QColor, QImage, QPainter

        style.METRICS["shadow_layers"] = 0
        background = style.CANVAS_COLORS["background"]
        image = QImage(120, 120, QImage.Format.Format_ARGB32)
        image.fill(QColor(background))
        painter = QPainter(image)
        try:
            card = QRectF(10, 10, 60, 40)
            style.paint_card_shadow(painter, card, style.METRICS["card_radius"])
        finally:
            painter.end()
        below = image.pixelColor(int(card.center().x()), int(card.bottom()) + 2)
        assert below.name() == QColor(background).name()


class TestRegisteredIconKeys:
    """Every ``NodeSpec.icon`` must name a glyph qtawesome can actually
    resolve -- ``qta_icon`` swallows unknown names (logging once per
    process), so a typo or a v5/v6 font mix-up (``mdi.`` is Material
    Design Icons 5; ``sphere``/``cone``/``cylinder`` only exist in
    ``mdi6.``) would otherwise ship as a silently blank header icon."""

    @pytest.mark.skipif(style.qta is None, reason="qtawesome not installed")
    def test_every_registered_icon_key_resolves(self):
        import json

        # Read the bundled charmap JSON directly: the live IconicFont only
        # fills its charmaps once a font is loaded (needs a QApplication).
        fonts_dir = Path(style.qta.__file__).parent / "fonts"
        charmaps = {
            prefix: set(json.loads((fonts_dir / charmap).read_text()))
            for prefix, _ttf, charmap in style.qta._BUNDLED_FONTS
        }
        assert charmaps.get("mdi"), "qtawesome mdi charmap missing"
        bad: list[str] = []
        for type_name, spec in NODE_REGISTRY.items():
            key = spec.icon
            if not key:
                continue
            prefix, _, name = key.partition(".")
            if name not in charmaps.get(prefix, set()):
                bad.append(f"{type_name}: {key}")
        assert not bad, "unresolvable qtawesome icon keys: " + ", ".join(bad)


class TestCanvasTabPortSidesStyleKeys:
    """The Canvas tab (GUI add-node default port sides, the
    zoom-percent bounds) and the output/component diamond glyph
    (``port_diamond_scale``) each get their own APP/METRICS keys."""

    _NEW_APP = (
        "new_node_input_side",
        "new_node_output_side",
        "zoom_min_pct",
        "zoom_max_pct",
    )
    _NEW_METRICS = ("port_diamond_scale",)

    def test_new_keys_present_in_live_tables(self):
        for key in self._NEW_APP:
            assert key in style.APP, key
        for key in self._NEW_METRICS:
            assert key in style.METRICS, key

    def test_new_keys_present_in_shipped_default_toml(self, tmp_path):
        sheet = tmp_path / "style.toml"
        written = style.write_default_stylesheet(sheet)
        assert written == sheet
        text = sheet.read_text(encoding="utf-8")
        for key in self._NEW_APP + self._NEW_METRICS:
            assert f"{key} = " in text, key


class TestLinkStyleAndSymmetricStyleKeys:
    """The Canvas tab's Links combo startup default
    (``APP["edge_style"]``), the angled link's stub/radius
    (``EDGE_STYLES``), and the range editor's symmetric-about-zero
    toggle glyph (``ICON_GLYPHS``)."""

    _NEW_APP = ("edge_style",)
    _NEW_EDGE_STYLES = (
        "elbow_stub",
        "elbow_radius",
        "waypoint_size",
        "cut_width",
        "cut_dash_on",
        "cut_dash_off",
        "cut_icon_size",
    )

    def test_new_keys_present_in_live_tables(self):
        for key in self._NEW_APP:
            assert key in style.APP, key
        for key in self._NEW_EDGE_STYLES:
            assert key in style.EDGE_STYLES, key

    def test_new_keys_present_in_shipped_default_toml(self, tmp_path):
        sheet = tmp_path / "style.toml"
        written = style.write_default_stylesheet(sheet)
        assert written == sheet
        text = sheet.read_text(encoding="utf-8")
        for key in self._NEW_APP + self._NEW_EDGE_STYLES:
            assert f"{key} = " in text, key

    def test_symmetric_glyph_present(self):
        assert style.ICON_GLYPHS["symmetric"] == "±"
        assert style.icon_glyph("symmetric") == "±"


class TestColorSwatchIcon:
    """``color_swatch_icon`` renders a circle: the disc carries the
    color, the corners outside it stay transparent (user request)."""

    def _image(self, value, size=24):
        from _pva.views.style import color_swatch_icon

        return color_swatch_icon(value, size).pixmap(size, size).toImage()

    def test_centre_is_the_color_and_corners_are_transparent(self, offscreen_qapp):
        image = self._image("#123456")
        centerc = image.pixelColor(12, 12)
        assert centerc.name() == "#123456"
        for x, y in ((0, 0), (23, 0), (0, 23), (23, 23)):
            assert image.pixelColor(x, y).alpha() == 0

    def test_blank_renders_surface_disc_with_transparent_corners(self, offscreen_qapp):
        from _pva.views import style

        image = self._image("")
        assert image.pixelColor(0, 0).alpha() == 0
        # Off the diagonal, inside the disc: the chrome surface fill.
        assert image.pixelColor(6, 12).name() == style.CHROME["surface"].lower()
        assert self._image(None) == image


class TestSpinArrowsAndSwitchOn:
    """Token-tinted spin/combo arrow SVGs written by
    :func:`~_pva.views.style.write_chrome_assets`, and the
    ``switch_on`` chrome color token for a toggled-on
    ``QToggleSwitch``."""

    def test_chrome_qss_references_the_written_arrow_files(self, restore_style):
        from _pva.base.paths import cache_dir

        qss = style.chrome_qss()
        assert style.CHROME["switch_on"] in qss
        up = cache_dir() / "chrome" / "spin_up.svg"
        down = cache_dir() / "chrome" / "spin_down.svg"
        assert f'url("{up.as_posix()}")' in qss
        assert f'url("{down.as_posix()}")' in qss
        assert up.is_file()
        assert down.is_file()
        assert style.CHROME["icon"] in up.read_text(encoding="utf-8")
        assert style.CHROME["icon"] in down.read_text(encoding="utf-8")

    def test_write_chrome_assets_warns_and_degrades_when_unwritable(
        self, tmp_path, monkeypatch
    ):
        blocked = tmp_path / "blocked"
        blocked.write_text("not a directory", encoding="utf-8")
        monkeypatch.setattr(style, "cache_dir", lambda: blocked)
        with pytest.warns(UserWarning, match="chrome arrow assets unwritable"):
            tokens = style.write_chrome_assets()
        assert tokens == {"arrow_up": "none", "arrow_down": "none"}
        # chrome_qss() must still render (never raise) on the same, still
        # unwritable cache dir.
        rendered = style.chrome_qss()
        assert "image: none" in rendered

    def test_switch_on_round_trips_through_default_stylesheet(
        self, tmp_path, restore_style
    ):
        sheet = tmp_path / "style.toml"
        style.write_default_stylesheet(sheet)
        text = sheet.read_text(encoding="utf-8")
        assert f'switch_on = "{style.CHROME["switch_on"]}"' in text


class TestParamLabelFont:
    def test_param_label_role_uses_its_own_size(self):
        font = style.canvas_font("param_label")
        assert font.pointSizeF() == float(style.FONTS["param_label_size"])
        assert float(style.FONTS["param_label_size"]) > float(style.FONTS["caption_size"])


class TestBoldVariant:
    def test_returns_a_bold_copy_leaving_the_original_untouched(self):
        from PySide6.QtGui import QFont

        font = QFont("Menlo", 10)
        bold = style.bold_variant(font)
        assert bold.bold() is True
        assert bold.family() == font.family()
        assert bold.pointSize() == font.pointSize()
        assert font.bold() is False


class TestPackRow:
    def test_pack_row_without_stretch_sets_spacing_only(self, offscreen_qapp) -> None:
        from PySide6.QtWidgets import QHBoxLayout

        packed = QHBoxLayout()
        style.pack_row(packed)
        assert packed.count() == 1
        assert packed.itemAt(0).spacerItem() is not None

        bare = QHBoxLayout()
        style.pack_row(bare, stretch=False)
        assert bare.count() == 0
        assert bare.spacing() == int(style.METRICS["form_label_spacing"])


@pytest.mark.usefixtures("restore_style")
class TestFontScale:
    """``FONTS["scale"]``, the UI font scale (SCHEMA § Global settings,
    Style -- Fonts): widget fonts scale, canvas item fonts do not."""

    def test_font_scale_clamps_and_tolerates_junk(self):
        assert style.FONTS["scale"] == 1.0
        assert style.font_scale() == 1.0
        style.FONTS["scale"] = 9.0
        assert style.font_scale() == style.FONT_SCALE_MAX
        style.FONTS["scale"] = 0.01
        assert style.font_scale() == style.FONT_SCALE_MIN
        style.FONTS["scale"] = float("nan")
        assert style.font_scale() == 1.0
        style.FONTS["scale"] = "big"
        assert style.font_scale() == 1.0

    def test_ui_font_scales_the_widget_roles_only(self):
        style.FONTS["scale"] = 1.5
        assert style.ui_font("param_label").pointSizeF() == pytest.approx(
            1.5 * float(style.FONTS["param_label_size"])
        )
        assert style.ui_font("caption").pointSizeF() == pytest.approx(
            1.5 * float(style.FONTS["caption_size"])
        )
        header = style.ui_font("header")
        assert header.pointSizeF() == pytest.approx(
            1.5 * float(style.FONTS["header_size"])
        )
        assert header.bold() == bool(style.FONTS["header_bold"])
        # Canvas item roles keep their unscaled sizes.
        assert style.canvas_font("port_label").pointSizeF() == style.FONTS[
            "port_label_size"
        ]
        assert style.canvas_font("caption").pointSizeF() == style.FONTS["caption_size"]
        with pytest.raises(KeyError):
            style.ui_font("port_label")

    def test_ui_font_matches_canvas_font_at_scale_one(self):
        for role in ("header", "param_label", "caption"):
            assert style.ui_font(role) == style.canvas_font(role)

    def test_canvas_title_divides_the_scale_back_out(self, offscreen_qapp):
        from PySide6.QtGui import QFont

        style.FONTS["scale"] = 2.0
        assert style.canvas_font("title").pointSizeF() == pytest.approx(
            QFont().pointSizeF() / 2.0
        )

    def test_chrome_px_tokens_scale(self):
        style.FONTS["scale"] = 1.5
        tokens = style.chrome_tokens()
        for key in ("error_label_size", "keycap_size"):
            expected = int(round(float(style.FONTS[key]) * 1.5))
            assert tokens[key] == f"{expected}px"

    def test_monospace_font_scales_an_explicit_terminal_size(self):
        style.FONTS["terminal_size"] = 10
        style.FONTS["scale"] = 2.0
        assert style.monospace_font().pointSizeF() == pytest.approx(20.0)

    def test_apply_chrome_scales_the_app_font_and_undoes_it(self, offscreen_qapp):
        app = offscreen_qapp
        saved = _snapshot_chrome(app)
        try:
            style.apply_chrome(app)
            base = app.font().pointSizeF()
            assert base > 0
            style.FONTS["scale"] = 1.5
            style.apply_chrome(app)
            assert app.font().family() == "Roboto Condensed"
            assert app.font().pointSizeF() == pytest.approx(1.5 * base)
            style.FONTS["scale"] = 1.0
            style.apply_chrome(app)
            assert app.font().pointSizeF() == pytest.approx(base)
        finally:
            _restore_chrome(app, saved)

    def test_apply_chrome_scales_the_platform_font_with_a_blank_family(
        self, offscreen_qapp
    ):
        app = offscreen_qapp
        saved = _snapshot_chrome(app)
        try:
            style.FONTS["family"] = ""
            style.FONTS["scale"] = 1.0
            style.apply_chrome(app)
            platform = app.font()
            style.FONTS["scale"] = 2.0
            with _warnings.catch_warnings():
                _warnings.simplefilter("error")
                style.apply_chrome(app)
            assert app.font().family() == platform.family()
            assert app.font().pointSizeF() == pytest.approx(2.0 * platform.pointSizeF())
            style.FONTS["scale"] = 1.0
            style.apply_chrome(app)
            assert app.font() == platform
        finally:
            _restore_chrome(app, saved)

    def test_nudge_font_scale_steps_clamps_resets_and_persists(self):
        assert style.nudge_font_scale(style.FONT_SCALE_STEP) == pytest.approx(1.1)
        assert style.FONTS["scale"] == pytest.approx(1.1)
        assert style.stylesheet_path().exists()
        style.FONTS["scale"] = style.FONT_SCALE_MAX
        assert style.nudge_font_scale(style.FONT_SCALE_STEP) == style.FONT_SCALE_MAX
        style.FONTS["scale"] = style.FONT_SCALE_MIN
        assert style.nudge_font_scale(-style.FONT_SCALE_STEP) == style.FONT_SCALE_MIN
        assert style.nudge_font_scale(None) == 1.0
        assert style.FONTS["scale"] == 1.0

    def test_scale_round_trips_through_the_stylesheet(self, tmp_path):
        path = tmp_path / "style.toml"
        style.FONTS["scale"] = 1.3
        style.save_stylesheet(path)
        style.FONTS["scale"] = 1.0
        style.load_stylesheet(path)
        assert style.FONTS["scale"] == pytest.approx(1.3)
