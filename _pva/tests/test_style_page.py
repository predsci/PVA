"""Tests for _pva/views/style_page.py: the Settings window's Style page."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QComboBox, QLabel, QToolButton

from _pva.base.errors import ValidationError
from _pva.views import style
from _pva.views.style_page import STYLE_SPECS, STYLE_TABS, StyleKind, StylePage


class TestStyleSpecsVocabulary:
    def test_every_spec_resolves_to_a_real_key(self):
        for spec in STYLE_SPECS:
            style.style_default(spec.section, spec.key)  # raises on a bad key

    def test_grid_switches_are_not_style_rows(self):
        keys = {(spec.section, spec.key) for spec in STYLE_SPECS}
        for key in ("show_grid", "snap_nodes", "snap_links"):
            assert ("app", key) not in keys

    def test_every_spec_tab_is_a_known_tab(self):
        for spec in STYLE_SPECS:
            assert spec.tab in STYLE_TABS, spec

    def test_kinds_match_default_types(self):
        for spec in STYLE_SPECS:
            default = style.style_default(spec.section, spec.key)
            if spec.kind is StyleKind.BOOL:
                assert isinstance(default, bool), spec
            elif spec.kind is StyleKind.COLOR:
                assert isinstance(default, str), spec
            elif spec.kind is StyleKind.INT:
                assert isinstance(default, int) and not isinstance(default, bool), spec
            elif spec.kind is StyleKind.FLOAT:
                assert isinstance(default, float), spec
            elif spec.kind is StyleKind.STR:
                assert isinstance(default, str), spec
            elif spec.kind is StyleKind.CHOICE:
                assert default in spec.choices, spec

    def test_window_tab_entries_are_all_restart(self):
        for spec in STYLE_SPECS:
            if spec.tab == "Window":
                assert spec.restart, spec

    def test_no_duplicate_section_key_pairs(self):
        keys = [(spec.section, spec.key) for spec in STYLE_SPECS]
        assert len(keys) == len(set(keys))

    def test_viewport_letterbox_spec_present(self):
        """The letterbox bars' color is editable on the Style page,
        live (no restart)."""
        spec = next(s for s in STYLE_SPECS if s.key == "viewport_letterbox")
        assert spec.section == "app"
        assert spec.kind is StyleKind.COLOR
        assert spec.tab == "Canvas"
        assert not spec.restart

    def test_param_card_pad_and_gap_specs_present(self):
        """The pane's card padding/gap are editable on the Style
        page's Layout tab, live (no restart, matching every other
        Layout metric)."""
        for key in ("param_card_pad", "param_card_gap"):
            spec = next(s for s in STYLE_SPECS if s.section == "metrics" and s.key == key)
            assert spec.kind is StyleKind.FLOAT
            assert spec.tab == "Layout"
            assert not spec.restart

    def test_switch_on_spec_present(self):
        """The toggle switch's on-track color is editable on the Style
        page's Colors tab, live (no restart)."""
        spec = next(s for s in STYLE_SPECS if (s.section, s.key) == ("chrome", "switch_on"))
        assert spec.kind is StyleKind.COLOR
        assert spec.tab == "Colors"
        assert not spec.restart


@pytest.mark.usefixtures("pva_home")
class TestStylePageWidgets:
    def _spec(self, kind: StyleKind, *, restart: bool = False):
        return next(s for s in STYLE_SPECS if s.kind is kind and s.restart == restart)

    def test_tabs_equal_style_tabs(self, offscreen_qapp, restore_style):
        page = StylePage()
        labels = [page._tabs.tabText(i) for i in range(page._tabs.count())]
        assert labels == list(STYLE_TABS)

    def test_color_editor_is_a_tool_button(self, offscreen_qapp, restore_style):
        page = StylePage()
        spec = self._spec(StyleKind.COLOR)
        widget, _setter = page._editors[(spec.section, spec.key)]
        assert isinstance(widget, QToolButton)

    def test_bool_editor_is_a_toggle_switch(self, offscreen_qapp, restore_style):
        from superqt import QToggleSwitch

        page = StylePage()
        spec = self._spec(StyleKind.BOOL)
        widget, _setter = page._editors[(spec.section, spec.key)]
        assert isinstance(widget, QToggleSwitch)

    def test_choice_editor_is_a_combo_box(self, offscreen_qapp, restore_style):
        page = StylePage()
        spec = self._spec(StyleKind.CHOICE)
        widget, _setter = page._editors[(spec.section, spec.key)]
        assert isinstance(widget, QComboBox)

    def _key(self, spec) -> tuple[str, str]:
        return (spec.section, spec.key)

    def test_staging_mutates_neither_live_table_nor_disk(
        self, offscreen_qapp, restore_style
    ):
        page = StylePage()
        spec = self._spec(StyleKind.FLOAT, restart=False)
        before = style.style_value(spec.section, spec.key)

        page._stage(self._key(spec), 12345.0)

        assert style.style_value(spec.section, spec.key) == before
        assert not style.stylesheet_path().exists()
        assert page.has_pending()

    def test_staging_back_to_live_value_clears_pending(
        self, offscreen_qapp, restore_style
    ):
        page = StylePage()
        spec = self._spec(StyleKind.FLOAT, restart=False)
        live = style.style_value(spec.section, spec.key)

        page._stage(self._key(spec), live + 1.0)
        assert page.has_pending()
        page._stage(self._key(spec), live)
        assert not page.has_pending()

    def test_pending_changed_emits_on_empty_nonempty_transitions(
        self, offscreen_qapp, restore_style
    ):
        page = StylePage()
        spec = self._spec(StyleKind.FLOAT, restart=False)
        live = style.style_value(spec.section, spec.key)
        seen: list[bool] = []
        page.pendingChanged.connect(seen.append)

        page._stage(self._key(spec), live + 1.0)
        page._stage(self._key(spec), live + 1.0)  # already pending: no re-emit
        page._stage(self._key(spec), live)  # back to live: clears pending

        assert seen == [True, False]

    def test_invalid_value_reverts_and_shows_error_and_stays_non_pending(
        self, offscreen_qapp, restore_style
    ):
        page = StylePage()
        spec = self._spec(StyleKind.FLOAT, restart=False)
        old = style.style_value(spec.section, spec.key)

        ok = page._stage(self._key(spec), "not-a-number")

        assert ok is False
        assert style.style_value(spec.section, spec.key) == old
        assert not page.has_pending()
        label = page._error_labels[(spec.section, spec.key)]
        assert label.text()

    def test_invalid_edit_logs_once_with_ok_false(self, offscreen_qapp, restore_style):
        logs: list[tuple[str, bool]] = []
        page = StylePage(log=lambda message, ok: logs.append((message, ok)))
        spec = self._spec(StyleKind.FLOAT, restart=False)

        page._stage(self._key(spec), "not-a-number")

        assert len(logs) == 1
        message, ok = logs[0]
        assert ok is False
        assert f"{spec.section}.{spec.key}" in message

    def test_apply_pending_writes_saves_once_and_emits_style_applied(
        self, offscreen_qapp, restore_style
    ):
        calls: list[bool] = []
        page = StylePage(on_style_applied=lambda: calls.append(True))
        spec = self._spec(StyleKind.FLOAT, restart=False)
        applied_signals: list[tuple[str, str]] = []
        page.styleApplied.connect(lambda s, k: applied_signals.append((s, k)))
        page._stage(self._key(spec), 12345.0)

        applied, restart_specs = page.apply_pending()

        assert applied is True
        assert restart_specs == []
        assert style.style_value(spec.section, spec.key) == 12345.0
        assert applied_signals == [(spec.section, spec.key)]
        assert calls == [True]
        assert not page.has_pending()
        assert style.stylesheet_path().is_file()
        import tomllib

        doc = tomllib.loads(style.stylesheet_path().read_text(encoding="utf-8"))
        assert doc[spec.section][spec.key] == 12345.0

    def test_apply_pending_with_only_restart_keys_skips_hook(
        self, offscreen_qapp, restore_style
    ):
        calls: list[bool] = []
        page = StylePage(on_style_applied=lambda: calls.append(True))
        spec = self._spec(StyleKind.INT, restart=True)
        page._stage(self._key(spec), 12345)

        applied, restart_specs = page.apply_pending()

        assert applied is True
        assert restart_specs == [spec]
        assert style.style_value(spec.section, spec.key) == 12345
        assert calls == []

    def test_apply_pending_with_nothing_pending_is_a_noop(
        self, offscreen_qapp, restore_style
    ):
        page = StylePage()
        assert page.apply_pending() == (False, [])

    def test_discard_pending_resyncs_editors_including_swatch_and_leaves_tables(
        self, offscreen_qapp, restore_style
    ):
        page = StylePage()
        float_spec = self._spec(StyleKind.FLOAT, restart=False)
        color_spec = self._spec(StyleKind.COLOR)
        color_key = self._key(color_spec)
        float_before = style.style_value(float_spec.section, float_spec.key)
        color_before = style.style_value(color_spec.section, color_spec.key)
        color_widget, color_setter = page._editors[color_key]
        icon_size = color_widget.iconSize()
        original_image = color_widget.icon().pixmap(icon_size).toImage()

        page._stage(self._key(float_spec), float_before + 1.0)
        page._stage(color_key, "#123456")
        color_setter("#123456")  # mirrors the swatch's own post-stage repaint
        staged_image = color_widget.icon().pixmap(icon_size).toImage()
        assert staged_image != original_image  # sanity: the swatch did change

        page.discard_pending()

        assert not page.has_pending()
        assert style.style_value(float_spec.section, float_spec.key) == float_before
        assert style.style_value(color_spec.section, color_spec.key) == color_before
        float_widget, _ = page._editors[self._key(float_spec)]
        assert float_widget.value() == float_before
        discarded_image = color_widget.icon().pixmap(icon_size).toImage()
        assert discarded_image == original_image  # swatch icon re-synced too

    def test_no_row_carries_a_restart_label(self, offscreen_qapp, restore_style):
        page = StylePage()
        labels = [
            w.text()
            for w in page.findChildren(QLabel)
            if w.property("role") == "muted"
        ]
        assert not any("restart" in text for text in labels)

    def test_restore_defaults_stages_without_writing(self, offscreen_qapp, restore_style):
        page = StylePage()
        spec = self._spec(StyleKind.FLOAT, restart=False)
        default = style.style_default(spec.section, spec.key)
        style.set_style_value(spec.section, spec.key, default + 1.0)

        page.restore_defaults()

        assert page.has_pending()
        assert style.style_value(spec.section, spec.key) == default + 1.0  # unwritten
        widget, _ = page._editors[self._key(spec)]
        assert widget.value() == default  # editor re-synced immediately

    def test_restore_defaults_stages_a_non_curated_key(self, offscreen_qapp, restore_style):
        page = StylePage()
        default = style.style_default("metrics", "port_slot")
        style.set_style_value("metrics", "port_slot", default + 1.0)

        page.restore_defaults()

        assert ("metrics", "port_slot") in page._pending
        assert style.style_value("metrics", "port_slot") == default + 1.0  # unwritten

    def test_restore_defaults_covers_the_scalar_schema_branch(
        self, offscreen_qapp, restore_style
    ):
        """``("colors", "selection")`` lives in ``_SCALAR_SCHEMA``, not
        a ``_SCHEMA`` table -- a distinct code path from the curated
        ``metrics``/``chrome`` table keys covered elsewhere."""
        page = StylePage()
        default = style.style_default("colors", "selection")
        style.set_style_value("colors", "selection", "#123456")

        page.restore_defaults()

        assert page._pending[("colors", "selection")] == default
        assert style.style_value("colors", "selection") == "#123456"  # unwritten
        page.apply_pending()
        assert style.style_value("colors", "selection") == default

    def test_restore_defaults_reverts_an_already_staged_non_default_edit(
        self, offscreen_qapp, restore_style
    ):
        """A key live at its default, staged to a
        non-default value, must have that staged value dropped by
        Restore Defaults -- the old live-value-only diff missed an
        already-staged edit, so Save would have written the stale
        staged value instead of the default."""
        page = StylePage()
        spec = self._spec(StyleKind.FLOAT, restart=False)
        key = (spec.section, spec.key)
        default = style.style_default(spec.section, spec.key)
        assert style.style_value(spec.section, spec.key) == default  # live at default
        page._stage(key, default + 1.0)
        assert page._pending[key] == default + 1.0

        page.restore_defaults()

        widget, _ = page._editors[key]
        assert widget.value() == default
        assert key not in page._pending  # staged non-default dropped, not kept

        page.apply_pending()
        assert style.style_value(spec.section, spec.key) == default

    def test_restore_defaults_stages_the_default_for_a_non_default_live_value(
        self, offscreen_qapp, restore_style
    ):
        page = StylePage()
        spec = self._spec(StyleKind.FLOAT, restart=False)
        key = (spec.section, spec.key)
        default = style.style_default(spec.section, spec.key)
        style.set_style_value(spec.section, spec.key, default + 1.0)

        page.restore_defaults()

        assert page._pending[key] == default
        page.apply_pending()
        assert style.style_value(spec.section, spec.key) == default

    def test_restore_defaults_then_discard_leaves_live_values_and_editors(
        self, offscreen_qapp, restore_style
    ):
        page = StylePage()
        spec = self._spec(StyleKind.FLOAT, restart=False)
        key = (spec.section, spec.key)
        default = style.style_default(spec.section, spec.key)
        style.set_style_value(spec.section, spec.key, default + 1.0)

        page.restore_defaults()
        page.discard_pending()

        assert not page.has_pending()
        assert style.style_value(spec.section, spec.key) == default + 1.0
        widget, _ = page._editors[key]
        assert widget.value() == default + 1.0


class TestSetStyleValueValidation:
    """Direct :func:`~_pva.views.style.set_style_value` coverage
    (mirrors ``test_style.py``, but scoped here alongside its one
    caller, :class:`~_pva.views.style_page.StylePage`)."""

    def test_rejects_wrong_type(self, restore_style):
        with pytest.raises(ValidationError):
            style.set_style_value("metrics", "pad", "nope")

    def test_rejects_unknown_key(self, restore_style):
        with pytest.raises(ValidationError):
            style.set_style_value("metrics", "no_such_key", 1.0)

    def test_rejects_unknown_section(self, restore_style):
        with pytest.raises(ValidationError):
            style.set_style_value("no_such_section", "pad", 1.0)


class TestViewportTokensNotOnStylePage:
    def test_viewport_tokens_not_on_style_page(self) -> None:
        """``viewport_background`` / ``viewport_text`` /
        ``viewport_font_size`` moved to Settings > Plotter
        (``base/plotter_theme.py``) -- only ``viewport_letterbox``
        (Qt chrome, not the pyvista theme) stays on the Style page."""
        keys = {s.key for s in STYLE_SPECS if s.section == "app"}
        assert "viewport_background" not in keys
        assert "viewport_text" not in keys
        assert "viewport_font_size" not in keys
        assert "viewport_letterbox" in keys


def test_font_scale_spec_present_and_bounded():
    """The UI font scale is the Fonts tab's first row, live (no
    restart), bounded to the clamp range ``font_scale`` applies."""
    from _pva.views.style import FONT_SCALE_MAX, FONT_SCALE_MIN, FONT_SCALE_STEP

    spec = next(s for s in STYLE_SPECS if (s.section, s.key) == ("fonts", "scale"))
    assert STYLE_SPECS[0] is spec
    assert spec.kind is StyleKind.FLOAT
    assert spec.tab == "Fonts"
    assert not spec.restart
    assert (spec.minimum, spec.maximum, spec.step) == (
        FONT_SCALE_MIN,
        FONT_SCALE_MAX,
        FONT_SCALE_STEP,
    )
