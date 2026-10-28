"""Tests for views/settings.py: the Settings window.

Offscreen throughout (the ungated ``offscreen_qapp`` fixture,
conftest.py) -- this module itself imports no pyvista, though
constructing a ``SettingsDialog`` now does, lazily, through its
Plotter page (``base/plotter_theme.py``'s own calls); that stays safe
under ``offscreen_qapp`` because it never builds a live VTK-backed
widget, only reads plain ``pv.global_theme`` values.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFocusEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
)

from _pva.base.settings import (
    NAMESPACE_LABELS,
    SETTING_SPECS,
    Settings,
    SettingKind,
    SettingSpec,
)
from _pva.base.templates import Template, TemplateNode, save_template
from _pva.views import settings as settings_mod
from _pva.views import style
from _pva.views.settings import (
    SettingsDialog,
    ConfirmButton,
    _GroupsTab,
    field_label,
    make_setting_editor,
    restore_defaults,
    settings_default_diff,
    settings_pages,
    settings_tabs,
    validate_setting,
)

#: A plain STR spec, standing in for the STR editor generically rather
#: than coupling these tests to one production key's wording (the two
#: production folder keys are DIRECTORY now -- STR plus a Browse…
#: button -- see ``TestSettingSpecs.test_capture_specs`` in
#: test_settings.py).
_STR_SPEC = SettingSpec("test.str", "Test", "A plain string field.", SettingKind.STR)
_DIR_SPEC = SettingSpec("test.dir", "Folder", "A folder.", SettingKind.DIRECTORY)

#: A plain BOOL spec, standing in for the BOOL editor generically
#: (production BOOL key: ``render.dim_stale``, see
#: ``TestDimStaleBoolSetting`` in test_settings.py).
_BOOL_SPEC = SettingSpec("test.bool", "Test", "A plain bool field.", SettingKind.BOOL)

#: A plain COLOR spec, standing in for the COLOR editor generically --
#: no production ``SETTING_SPECS`` key uses COLOR (the Plotter page's
#: curated pyvista-theme fields, ``base/plotter_theme.py``, are its
#: first consumer).
_COLOR_SPEC = SettingSpec("test.color", "Test", "A color field.", SettingKind.COLOR)

#: A CHOICE spec with ``APP["searchable_choice_min"]`` choices or more,
#: standing in for the searchable-combo threshold generically -- no
#: production CHOICE key reaches the threshold today.
_SEARCHABLE_CHOICE_SPEC = SettingSpec(
    "test.searchable_choice",
    "Test",
    "A CHOICE field with enough choices to go searchable.",
    SettingKind.CHOICE,
    choices=tuple(
        f"choice_{i}" for i in range(int(style.APP["searchable_choice_min"]))
    ),
)


def _save(directory: Path, name: str = "Original") -> Path:
    tmpl = Template(
        name=name,
        nodes=(TemplateNode(type="File", title="File", position=(0.0, 0.0)),),
        edges=(),
    )
    return save_template(tmpl, directory)


# ---------------------------------------------------------------------------
# Pure halves
# ---------------------------------------------------------------------------


class TestSettingsTabs:
    def test_order_matches_namespace_labels(self):
        tabs = settings_tabs(SETTING_SPECS)
        assert [ns for ns, _label, _specs in tabs] == list(NAMESPACE_LABELS)

    def test_labels_match_namespace_labels(self):
        tabs = settings_tabs(SETTING_SPECS)
        assert [label for _ns, label, _specs in tabs] == list(NAMESPACE_LABELS.values())

    def test_coverage_is_exactly_setting_specs(self):
        tabs = settings_tabs(SETTING_SPECS)
        seen = {spec.key for _ns, _label, specs in tabs for spec in specs}
        assert seen == set(SETTING_SPECS)

    def test_specs_grouped_under_their_own_namespace(self):
        tabs = settings_tabs(SETTING_SPECS)
        by_ns = {ns: specs for ns, _label, specs in tabs}
        for spec in by_ns["cache"]:
            assert spec.namespace == "cache"
        for spec in by_ns["tracer"]:
            assert spec.namespace == "tracer"

    def test_picking_tab_comes_right_after_render(self):
        # The ⌖ one-shot pick's Picking tab (picking.picker /
        # picking.tolerance) comes right after Render.
        tabs = settings_tabs(SETTING_SPECS)
        labels = [label for _ns, label, _specs in tabs]
        render_index = labels.index("Render")
        assert labels[render_index + 1] == "Picking"
        picking_specs = next(specs for ns, _label, specs in tabs if ns == "picking")
        assert {spec.key for spec in picking_specs} == {
            "picking.picker",
            "picking.tolerance",
        }


class TestRestoreDefaults:
    def test_returns_exactly_the_changed_keys(self, tmp_path: Path):
        settings = Settings(path=tmp_path / "settings.yaml")
        settings.set("tracer.n", 5)
        settings.set("render.opacity", 0.5)
        changed = restore_defaults(settings)
        assert {key for key, _old, _new in changed} == {
            "tracer.n",
            "render.opacity",
        }
        for key, _old, new in changed:
            assert new == Settings.DEFAULTS[key]

    def test_writes_defaults_to_disk(self, tmp_path: Path):
        cfg = tmp_path / "settings.yaml"
        settings = Settings(path=cfg)
        settings.set("tracer.n", 5)
        restore_defaults(settings)
        reloaded = Settings(path=cfg).load()
        assert dict(reloaded.items()) == Settings.DEFAULTS

    def test_no_changes_returns_empty(self, tmp_path: Path):
        settings = Settings(path=tmp_path / "settings.yaml")
        assert restore_defaults(settings) == []


class TestValidateSetting:
    def test_valid_value_ok_and_writes_nothing(self, tmp_path: Path):
        settings = Settings(path=tmp_path / "settings.yaml")
        ok, message = validate_setting(settings, "tracer.n", 55)
        assert ok is True
        assert "55" in message
        assert settings.get("tracer.n") == Settings.DEFAULTS["tracer.n"]

    def test_bad_value_reports_failure_and_writes_nothing(self, tmp_path: Path):
        settings = Settings(path=tmp_path / "settings.yaml")
        ok, message = validate_setting(settings, "tracer.n", 0)
        assert ok is False
        assert "tracer.n" in message
        assert settings.get("tracer.n") == Settings.DEFAULTS["tracer.n"]

    def test_unknown_key_reports_failure(self, tmp_path: Path):
        settings = Settings(path=tmp_path / "settings.yaml")
        ok, message = validate_setting(settings, "no.such.key", 1)
        assert ok is False


class TestSettingsDefaultDiff:
    def test_returns_exactly_the_changed_keys_without_writing(self, tmp_path: Path):
        cfg = tmp_path / "settings.yaml"
        settings = Settings(path=cfg)
        settings.set("tracer.n", 5)
        settings.set("render.opacity", 0.5)

        diff = settings_default_diff(settings)

        assert {key for key, _default in diff} == {"tracer.n", "render.opacity"}
        for key, default in diff:
            assert default == Settings.DEFAULTS[key]
        # non-mutating and never persisted
        assert settings.get("tracer.n") == 5
        assert not cfg.exists()

    def test_no_changes_returns_empty(self, tmp_path: Path):
        settings = Settings(path=tmp_path / "settings.yaml")
        assert settings_default_diff(settings) == []


class TestFieldLabel:
    def test_with_unit(self):
        assert field_label(SETTING_SPECS["tracer.r"]) == "Launch radius (R_sun)"

    def test_without_unit(self):
        assert field_label(SETTING_SPECS["render.colormap"]) == "Colormap"


# ---------------------------------------------------------------------------
# make_setting_editor
# ---------------------------------------------------------------------------


class TestMakeSettingEditor:
    def test_int_spin_has_bounds_and_keyboard_tracking_off(self, offscreen_qapp):
        spec = SETTING_SPECS["tracer.n"]
        widget, _setter = make_setting_editor(spec, 100, lambda v: None)
        assert isinstance(widget, QSpinBox)
        assert widget.minimum() == 1
        assert widget.maximum() == 100_000
        assert widget.keyboardTracking() is False

    def test_float_spin_uses_spec_decimals(self, offscreen_qapp):
        spec = SETTING_SPECS["align.rtol"]
        widget, _setter = make_setting_editor(spec, 1e-5, lambda v: None)
        assert isinstance(widget, QDoubleSpinBox)
        assert widget.decimals() == 8

    def test_float_spin_shows_unit_suffix(self, offscreen_qapp):
        spec = SETTING_SPECS["tracer.r"]
        widget, _setter = make_setting_editor(spec, 1.05, lambda v: None)
        assert "R_sun" in widget.suffix()

    def test_choice_editor_is_combo_with_choices(self, offscreen_qapp):
        spec = SETTING_SPECS["units.length"]
        widget, _setter = make_setting_editor(spec, "R_sun", lambda v: None)
        assert isinstance(widget, QComboBox)
        assert [widget.itemText(i) for i in range(widget.count())] == list(spec.choices)
        assert widget.currentText() == "R_sun"

    def test_choice_with_enough_choices_is_searchable(self, offscreen_qapp):
        """A CHOICE key with ``APP["searchable_choice_min"]`` choices
        or more builds a ``QSearchableComboBox`` (mirrors
        ``views/editors.py``'s own CHOICE editor's threshold) --
        commits still deliver item data, and a blank/unmatched value
        clears the line edit."""
        from superqt import QSearchableComboBox

        spec = _SEARCHABLE_CHOICE_SPEC
        commits: list[object] = []
        widget, setter = make_setting_editor(spec, spec.choices[0], commits.append)
        assert isinstance(widget, QSearchableComboBox)

        widget.setCurrentIndex(1)
        assert commits == [spec.choices[1]]

        setter("not-a-choice")
        assert widget.currentIndex() == -1
        assert widget.lineEdit().text() == ""

    def test_str_editor_is_line_edit(self, offscreen_qapp):
        widget, _setter = make_setting_editor(_STR_SPEC, "viridis", lambda v: None)
        assert isinstance(widget, QLineEdit)
        assert widget.text() == "viridis"

    def test_colormap_editor_is_a_colormap_combo(self, offscreen_qapp):
        """The flat, type-to-filter ``QColormapComboBox`` replaces the
        grouped-header combo -- the current selection's ``Qt.UserRole``
        item data is our own base name, not cmap's (possibly
        namespaced) ``Colormap.name``."""
        from superqt.cmap import QColormapComboBox

        spec = SETTING_SPECS["render.colormap"]
        widget, _setter = make_setting_editor(spec, "viridis", lambda v: None)
        assert isinstance(widget, QColormapComboBox)
        assert (
            widget.itemData(widget.currentIndex(), Qt.ItemDataRole.UserRole)
            == "viridis"
        )

    def test_colormap_editor_lists_no_custom_names(self, offscreen_qapp):
        """Settings defaults keep the stock catalog, so a deleted custom
        map can never wipe a setting on load."""
        from _pva.base import custom_colormaps

        custom_colormaps.register_overlay(
            [
                custom_colormaps.CustomColormap(
                    "Mine", ((0.0, "#000000"), (1.0, "#ffffff"))
                )
            ]
        )
        spec = SETTING_SPECS["render.colormap"]
        widget, _setter = make_setting_editor(spec, "viridis", lambda v: None)
        names = [
            widget.itemData(i, Qt.ItemDataRole.UserRole) for i in range(widget.count())
        ]
        assert names and not any(str(n).startswith("@") for n in names)

    def test_colormap_editor_is_a_full_width_swatch(self, offscreen_qapp):
        """``_make_colormap_setting_editor`` builds through
        ``new_colormap_combo`` too, so the Settings window's own
        colormap field matches the parameter editor's full-width
        closed swatch, painted through the same ``ColormapField``
        (full width alone hides the name)."""
        from _pva.views.editors import ColormapField

        spec = SETTING_SPECS["render.colormap"]
        widget, _setter = make_setting_editor(spec, "viridis", lambda v: None)
        assert isinstance(widget.lineEdit(), ColormapField)
        assert widget.lineEdit().fractionalColormapWidth() == 1.0

    def test_colormap_editor_commits_the_base_name(self, offscreen_qapp):
        spec = SETTING_SPECS["render.colormap"]
        commits: list[object] = []
        widget, _setter = make_setting_editor(spec, "viridis", commits.append)
        target_row = widget.findData("plasma", Qt.ItemDataRole.UserRole)
        assert target_row >= 0
        widget.setCurrentIndex(target_row)
        assert commits == ["plasma"]

    def test_spin_setter_does_not_fire_commit(self, offscreen_qapp):
        spec = SETTING_SPECS["tracer.n"]
        commits: list[object] = []
        widget, setter = make_setting_editor(spec, 100, commits.append)
        setter(50)
        assert commits == []
        assert widget.value() == 50

    def test_choice_setter_does_not_fire_commit(self, offscreen_qapp):
        spec = SETTING_SPECS["units.angle"]
        commits: list[object] = []
        widget, setter = make_setting_editor(spec, "deg", commits.append)
        setter("rad")
        assert commits == []
        assert widget.currentText() == "rad"

    def test_directory_editor_is_line_edit_plus_browse(self, offscreen_qapp):
        widget, _setter = make_setting_editor(_DIR_SPEC, "/a/b", lambda v: None)
        line = widget.findChild(QLineEdit)
        button = widget.findChild(QPushButton)
        assert line is not None and line.text() == "/a/b"
        assert button is not None and button.text() == "Browse…"
        assert button.autoDefault() is False

    def test_directory_browse_commits_the_picked_folder(
        self, offscreen_qapp, monkeypatch
    ):
        commits: list = []
        widget, _setter = make_setting_editor(_DIR_SPEC, "/a/b", commits.append)
        seen: list[tuple] = []

        def fake_pick(parent, caption, start):
            seen.append((caption, start))
            return "/picked/dir"

        monkeypatch.setattr(
            settings_mod.QFileDialog, "getExistingDirectory", staticmethod(fake_pick)
        )
        widget.findChild(QPushButton).click()
        assert seen == [("Folder", "/a/b")]
        assert widget.findChild(QLineEdit).text() == "/picked/dir"
        assert commits == ["/picked/dir"]

    def test_directory_browse_cancel_commits_nothing(self, offscreen_qapp, monkeypatch):
        commits: list = []
        widget, _setter = make_setting_editor(_DIR_SPEC, "", commits.append)
        monkeypatch.setattr(
            settings_mod.QFileDialog,
            "getExistingDirectory",
            staticmethod(lambda parent, caption, start: ""),
        )
        widget.findChild(QPushButton).click()
        assert widget.findChild(QLineEdit).text() == ""
        assert commits == []

    def test_directory_blank_starts_the_picker_at_home(
        self, offscreen_qapp, monkeypatch
    ):
        widget, _setter = make_setting_editor(_DIR_SPEC, "", lambda v: None)
        seen: list[str] = []
        monkeypatch.setattr(
            settings_mod.QFileDialog,
            "getExistingDirectory",
            staticmethod(lambda parent, caption, start: seen.append(start) or ""),
        )
        widget.findChild(QPushButton).click()
        assert seen == [str(Path.home())]

    def test_directory_setter_resyncs_without_commit(self, offscreen_qapp):
        commits: list = []
        widget, setter = make_setting_editor(_DIR_SPEC, "/a", commits.append)
        setter("/z")
        assert widget.findChild(QLineEdit).text() == "/z"
        assert commits == []

    def test_dialog_is_not_a_tool_window(self, offscreen_qapp, tmp_path):
        from PySide6.QtCore import Qt

        dialog = SettingsDialog(Settings(path=tmp_path / "s.yaml"))
        assert (dialog.windowFlags() & Qt.WindowType.WindowType_Mask) == Qt.WindowType.Window

    def test_dialog_folder_rows_carry_browse_buttons(self, offscreen_qapp, tmp_path):
        dialog = SettingsDialog(Settings(path=tmp_path / "s.yaml"))
        for key in ("data.directory", "data.export_directory", "capture.directory"):
            widget, _setter = dialog._editors[key]
            button = widget.findChild(QPushButton)
            assert button is not None and button.text() == "Browse…", key

    def test_str_setter_does_not_fire_commit(self, offscreen_qapp):
        commits: list[object] = []
        widget, setter = make_setting_editor(_STR_SPEC, "viridis", commits.append)
        setter("plasma")
        assert commits == []
        assert widget.text() == "plasma"

    def test_spin_commits_on_value_changed(self, offscreen_qapp):
        spec = SETTING_SPECS["tracer.n"]
        commits: list[object] = []
        widget, _setter = make_setting_editor(spec, 100, commits.append)
        widget.setValue(50)
        assert commits == [50]

    def test_combo_commits_on_index_changed(self, offscreen_qapp):
        spec = SETTING_SPECS["units.length"]
        commits: list[object] = []
        widget, _setter = make_setting_editor(spec, "R_sun", commits.append)
        widget.setCurrentIndex(1)
        assert commits == [spec.choices[1]]

    def test_bool_editor_is_a_toggle_switch(self, offscreen_qapp):
        from superqt import QToggleSwitch

        widget, _setter = make_setting_editor(_BOOL_SPEC, False, lambda v: None)
        assert isinstance(widget, QToggleSwitch)
        assert widget.isChecked() is False

    def test_bool_commits_on_toggle(self, offscreen_qapp):
        commits: list[object] = []
        widget, _setter = make_setting_editor(_BOOL_SPEC, False, commits.append)
        widget.setChecked(True)
        assert commits == [True]

    def test_bool_setter_does_not_fire_commit(self, offscreen_qapp):
        commits: list[object] = []
        widget, setter = make_setting_editor(_BOOL_SPEC, False, commits.append)
        setter(True)
        assert commits == []
        assert widget.isChecked() is True

    def test_make_setting_editor_color_swatch(self, offscreen_qapp, monkeypatch):
        """The lifted COLOR editor (``_make_color_setting_editor``,
        formerly the Style page's own private copy): a swatch
        ``QToolButton`` that stages first and repaints only once the
        commit is accepted -- never on a rejected one."""
        from PySide6.QtGui import QColor
        from PySide6.QtWidgets import QColorDialog, QToolButton

        widget, setter = make_setting_editor(_COLOR_SPEC, "#112233", lambda v: True)
        assert isinstance(widget, QToolButton)
        assert widget.property("role") == "swatch"
        before = widget.icon().pixmap(widget.iconSize()).toImage()

        monkeypatch.setattr(
            QColorDialog, "getColor", staticmethod(lambda *a, **k: QColor("#445566"))
        )
        widget.click()
        after_accept = widget.icon().pixmap(widget.iconSize()).toImage()
        assert after_accept != before

        commits: list[object] = []
        widget2, _setter2 = make_setting_editor(
            _COLOR_SPEC, "#112233", lambda v: commits.append(v) or False
        )
        before2 = widget2.icon().pixmap(widget2.iconSize()).toImage()
        widget2.click()
        after_reject = widget2.icon().pixmap(widget2.iconSize()).toImage()
        assert commits == ["#445566"]
        assert after_reject == before2  # rejected commit: swatch untouched

    def test_str_commits_only_when_changed(self, offscreen_qapp):
        commits: list[object] = []
        widget, _setter = make_setting_editor(_STR_SPEC, "viridis", commits.append)
        widget.setText("viridis")
        widget.editingFinished.emit()
        assert commits == []  # unchanged text: no commit
        widget.setText("plasma")
        widget.editingFinished.emit()
        assert commits == ["plasma"]


# ---------------------------------------------------------------------------
# SettingsDialog
# ---------------------------------------------------------------------------


class TestSettingsDialog:
    def test_tabs_are_namespace_labels_plus_groups(self, offscreen_qapp, tmp_path):
        # The Defaults page's own QTabWidget is ``dialog._tabs``
        # specifically -- ``findChild(QTabWidget)`` would be ambiguous
        # (the Style/Shortcuts pages each carry their own inner
        # QTabWidget too).
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        tabs = dialog._tabs
        labels = [tabs.tabText(i) for i in range(tabs.count())]
        assert labels == [*NAMESPACE_LABELS.values(), "Groups"]

    def test_data_tab_is_present_directly_before_capture(self, offscreen_qapp, tmp_path):
        """A Reader node's Download destination override (base/
        datafiles.py's ``data_directory``) got its own tab."""
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        tabs = dialog._tabs
        labels = [tabs.tabText(i) for i in range(tabs.count())]
        assert "Data" in labels
        assert labels.index("Data") == labels.index("Capture") - 1

    def test_non_modal(self, offscreen_qapp, tmp_path):
        dialog = SettingsDialog(Settings(path=tmp_path / "settings.yaml"))
        assert dialog.isModal() is False

    def test_save_discard_buttons_disabled_when_nothing_pending(
        self, offscreen_qapp, tmp_path
    ):
        dialog = SettingsDialog(Settings(path=tmp_path / "settings.yaml"))
        assert not dialog._save_button.isEnabled()
        assert not dialog._discard_button.isEnabled()

    def test_staging_an_edit_enables_buttons_writes_nothing_and_shows_no_error(
        self, offscreen_qapp, tmp_path
    ):
        cfg = tmp_path / "settings.yaml"
        settings = Settings(path=cfg)
        dialog = SettingsDialog(settings)

        dialog._stage("tracer.n", 42)

        assert dialog._save_button.isEnabled()
        assert dialog._discard_button.isEnabled()
        assert settings.get("tracer.n") == Settings.DEFAULTS["tracer.n"]
        assert not cfg.exists()
        assert not dialog._error_labels["tracer.n"].isVisible()

    def test_staging_back_to_live_value_disables_buttons_again(
        self, offscreen_qapp, tmp_path
    ):
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        dialog._stage("tracer.n", 42)
        assert dialog._save_button.isEnabled()

        dialog._stage("tracer.n", Settings.DEFAULTS["tracer.n"])

        assert not dialog._save_button.isEnabled()
        assert not dialog._discard_button.isEnabled()

    def test_invalid_value_shows_hint_leaves_file_unchanged_resyncs_and_stays_non_pending(
        self, offscreen_qapp, tmp_path
    ):
        # "cache.threshold" lives on the Cache tab -- the QTabWidget's
        # default current page, so its row is actually shown without
        # needing to switch tabs first.
        cfg = tmp_path / "settings.yaml"
        settings = Settings(path=cfg)
        logs: list[tuple[str, bool]] = []
        dialog = SettingsDialog(settings, log=lambda m, ok: logs.append((m, ok)))
        dialog.show()  # isVisible() reflects the ancestor chain too
        widget, _setter = dialog._editors["cache.threshold"]

        dialog._stage("cache.threshold", -1.0)  # below minimum

        assert settings.get("cache.threshold") == Settings.DEFAULTS["cache.threshold"]
        assert not cfg.exists()
        error_label = dialog._error_labels["cache.threshold"]
        assert error_label.isVisible()
        assert error_label.text()
        assert widget.value() == Settings.DEFAULTS["cache.threshold"]  # re-synced
        assert not dialog.has_pending()
        assert logs and logs[-1][1] is False

    def test_a_later_valid_stage_clears_the_hint(self, offscreen_qapp, tmp_path):
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        dialog.show()
        dialog._stage("cache.threshold", -1.0)
        assert dialog._error_labels["cache.threshold"].isVisible()
        dialog._stage("cache.threshold", 0.5)
        assert not dialog._error_labels["cache.threshold"].isVisible()

    def test_save_changes_writes_every_pending_key_once_and_clears_pending(
        self, offscreen_qapp, tmp_path
    ):
        cfg = tmp_path / "settings.yaml"
        settings = Settings(path=cfg)
        logs: list[tuple[str, bool]] = []
        dialog = SettingsDialog(settings, log=lambda m, ok: logs.append((m, ok)))
        applied: list[tuple[str, object]] = []
        dialog.settingApplied.connect(lambda k, v: applied.append((k, v)))
        dialog._stage("tracer.n", 42)
        dialog._stage("units.length", "AU")

        dialog.save_changes()

        assert settings.get("tracer.n") == 42
        assert settings.get("units.length") == "AU"
        reloaded = Settings(path=cfg).load()
        assert reloaded.get("tracer.n") == 42
        assert reloaded.get("units.length") == "AU"
        assert set(applied) == {("tracer.n", 42), ("units.length", "AU")}
        assert logs and logs[-1][1] is True
        assert not dialog.has_pending()
        assert not dialog._save_button.isEnabled()

    def test_discard_changes_resyncs_editors_and_writes_nothing(
        self, offscreen_qapp, tmp_path
    ):
        cfg = tmp_path / "settings.yaml"
        settings = Settings(path=cfg)
        dialog = SettingsDialog(settings)
        dialog._stage("tracer.n", 42)
        widget, _setter = dialog._editors["tracer.n"]

        dialog.discard_changes()

        assert not dialog.has_pending()
        assert settings.get("tracer.n") == Settings.DEFAULTS["tracer.n"]
        assert widget.value() == Settings.DEFAULTS["tracer.n"]
        assert not cfg.exists()

    def test_restore_defaults_button_stages_without_writing(
        self, offscreen_qapp, tmp_path
    ):
        cfg = tmp_path / "settings.yaml"
        settings = Settings(path=cfg)
        settings.set("tracer.n", 5)
        settings.set("units.length", "AU")
        dialog = SettingsDialog(settings)

        dialog._on_restore_defaults()

        int_widget, _ = dialog._editors["tracer.n"]
        assert int_widget.value() == Settings.DEFAULTS["tracer.n"]
        combo_widget, _ = dialog._editors["units.length"]
        assert combo_widget.currentText() == Settings.DEFAULTS["units.length"]
        assert dialog.has_pending()
        assert not cfg.exists()  # nothing written until Save
        assert settings.get("tracer.n") == 5  # unwritten
        dialog.save_changes()
        reloaded = Settings(path=cfg).load()
        assert dict(reloaded.items()) == Settings.DEFAULTS

    def test_restore_defaults_reverts_an_already_staged_non_default_edit(
        self, offscreen_qapp, tmp_path
    ):
        """``tracer.n`` live at its default (100); staging 5 then
        Restore Defaults must drop the staged 5 -- a live-value-only
        diff would miss an already-staged edit, so Save would write 5
        instead of the default."""
        cfg = tmp_path / "settings.yaml"
        settings = Settings(path=cfg)
        dialog = SettingsDialog(settings)
        assert settings.get("tracer.n") == Settings.DEFAULTS["tracer.n"]
        dialog._stage("tracer.n", 5)
        assert dialog._pending["tracer.n"] == 5

        dialog._on_restore_defaults()

        int_widget, _ = dialog._editors["tracer.n"]
        assert int_widget.value() == Settings.DEFAULTS["tracer.n"]
        assert "tracer.n" not in dialog._pending  # staged 5 dropped, not kept

        dialog.save_changes()
        reloaded = Settings(path=cfg).load()
        assert reloaded.get("tracer.n") == Settings.DEFAULTS["tracer.n"]

    def test_restore_defaults_stages_the_default_for_a_non_default_live_value(
        self, offscreen_qapp, tmp_path
    ):
        cfg = tmp_path / "settings.yaml"
        settings = Settings(path=cfg)
        settings.set("tracer.n", 7)
        dialog = SettingsDialog(settings)

        dialog._on_restore_defaults()

        assert dialog._pending["tracer.n"] == Settings.DEFAULTS["tracer.n"]
        dialog.save_changes()
        reloaded = Settings(path=cfg).load()
        assert reloaded.get("tracer.n") == Settings.DEFAULTS["tracer.n"]

    def test_restore_defaults_then_discard_leaves_live_values_and_editors(
        self, offscreen_qapp, tmp_path
    ):
        cfg = tmp_path / "settings.yaml"
        settings = Settings(path=cfg)
        settings.set("tracer.n", 7)
        dialog = SettingsDialog(settings)

        dialog._on_restore_defaults()
        dialog.discard_changes()

        assert not dialog.has_pending()
        assert settings.get("tracer.n") == 7
        int_widget, _ = dialog._editors["tracer.n"]
        assert int_widget.value() == 7
        assert not cfg.exists()


# ---------------------------------------------------------------------------
# Close/exit guard, restart notice
# ---------------------------------------------------------------------------


class TestEnterCommitsWithoutRestoring:
    """Enter in an editor used to "click" the dialog's default button
    -- Restore Defaults, the first auto-default ``QPushButton`` built
    -- reverting the page the user had just edited.  Enter now stays
    inside the editor."""

    def test_no_button_is_auto_default(self, offscreen_qapp, tmp_path):
        dialog = SettingsDialog(Settings(path=tmp_path / "s.yaml"))
        buttons = dialog.findChildren(QPushButton)
        assert buttons  # the four footer buttons at least
        assert not any(b.autoDefault() or b.isDefault() for b in buttons)

    def test_enter_in_a_spin_editor_keeps_the_edit(self, offscreen_qapp, tmp_path):
        settings = Settings(path=tmp_path / "s.yaml")
        dialog = SettingsDialog(settings)
        dialog.show()
        fired: list[str] = []
        dialog._restore_button.clicked.connect(lambda: fired.append("restore"))
        spin, _ = dialog._editors["tracer.n"]
        assert isinstance(spin, QSpinBox)
        spin.setFocus()
        spin.selectAll()
        QTest.keyClicks(spin, "7")
        QTest.keyClick(spin, Qt.Key.Key_Return)
        offscreen_qapp.processEvents()
        assert fired == []
        assert spin.value() == 7
        assert dialog._pending == {"tracer.n": 7}

    def test_enter_in_a_line_editor_keeps_the_edit(self, offscreen_qapp, tmp_path):
        settings = Settings(path=tmp_path / "s.yaml")
        dialog = SettingsDialog(settings)
        dialog.show()
        fired: list[str] = []
        dialog._restore_button.clicked.connect(lambda: fired.append("restore"))
        key = "capture.directory"  # a DIRECTORY row: line edit + Browse…
        widget, _ = dialog._editors[key]
        line = widget.findChild(QLineEdit)
        assert line is not None
        line.setFocus()
        line.selectAll()
        QTest.keyClicks(line, "abc")
        QTest.keyClick(line, Qt.Key.Key_Return)
        offscreen_qapp.processEvents()
        assert fired == []
        assert line.text() == "abc"
        assert dialog._pending == {key: "abc"}


class TestSettingsDialogCloseGuard:
    def test_close_without_pending_does_not_prompt(
        self, offscreen_qapp, tmp_path, monkeypatch
    ):
        calls: list[str] = []
        monkeypatch.setattr(
            settings_mod, "ask_settings_discard", lambda parent: calls.append("asked")
        )
        dialog = SettingsDialog(Settings(path=tmp_path / "settings.yaml"))

        assert dialog.confirm_close() is True
        assert calls == []

    def test_confirm_close_cancel_returns_false_and_keeps_pending(
        self, offscreen_qapp, tmp_path, monkeypatch
    ):
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        dialog._stage("tracer.n", 42)
        monkeypatch.setattr(settings_mod, "ask_settings_discard", lambda parent: "cancel")

        assert dialog.confirm_close() is False
        assert dialog.has_pending()

    def test_confirm_close_discard_reverts_and_returns_true(
        self, offscreen_qapp, tmp_path, monkeypatch
    ):
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        dialog._stage("tracer.n", 42)
        monkeypatch.setattr(
            settings_mod, "ask_settings_discard", lambda parent: "discard"
        )

        assert dialog.confirm_close() is True
        assert not dialog.has_pending()
        assert settings.get("tracer.n") == Settings.DEFAULTS["tracer.n"]

    def test_confirm_close_save_writes_and_returns_true(
        self, offscreen_qapp, tmp_path, monkeypatch
    ):
        cfg = tmp_path / "settings.yaml"
        settings = Settings(path=cfg)
        dialog = SettingsDialog(settings)
        dialog._stage("tracer.n", 42)
        monkeypatch.setattr(settings_mod, "ask_settings_discard", lambda parent: "save")

        assert dialog.confirm_close() is True
        assert not dialog.has_pending()
        reloaded = Settings(path=cfg).load()
        assert reloaded.get("tracer.n") == 42

    def test_close_event_cancel_ignores_the_event(
        self, offscreen_qapp, tmp_path, monkeypatch
    ):
        from PySide6.QtGui import QCloseEvent

        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        dialog._stage("tracer.n", 42)
        monkeypatch.setattr(settings_mod, "ask_settings_discard", lambda parent: "cancel")

        event = QCloseEvent()
        dialog.closeEvent(event)

        assert event.isAccepted() is False
        assert dialog.has_pending()

    def test_close_event_discard_accepts(self, offscreen_qapp, tmp_path, monkeypatch):
        from PySide6.QtGui import QCloseEvent

        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        dialog._stage("tracer.n", 42)
        monkeypatch.setattr(
            settings_mod, "ask_settings_discard", lambda parent: "discard"
        )

        event = QCloseEvent()
        dialog.closeEvent(event)

        assert event.isAccepted() is True
        assert not dialog.has_pending()

    def test_close_event_save_writes_and_accepts(
        self, offscreen_qapp, tmp_path, monkeypatch
    ):
        from PySide6.QtGui import QCloseEvent

        cfg = tmp_path / "settings.yaml"
        settings = Settings(path=cfg)
        dialog = SettingsDialog(settings)
        dialog._stage("tracer.n", 42)
        monkeypatch.setattr(settings_mod, "ask_settings_discard", lambda parent: "save")

        event = QCloseEvent()
        dialog.closeEvent(event)

        assert event.isAccepted() is True
        assert not dialog.has_pending()
        reloaded = Settings(path=cfg).load()
        assert reloaded.get("tracer.n") == 42

    def test_close_event_without_pending_does_not_prompt(
        self, offscreen_qapp, tmp_path, monkeypatch
    ):
        from PySide6.QtGui import QCloseEvent

        calls: list[str] = []
        monkeypatch.setattr(
            settings_mod, "ask_settings_discard", lambda parent: calls.append("asked")
        )
        dialog = SettingsDialog(Settings(path=tmp_path / "settings.yaml"))

        event = QCloseEvent()
        dialog.closeEvent(event)

        assert event.isAccepted() is True
        assert calls == []

    def test_notify_restart_called_when_a_window_tab_key_is_saved(
        self, offscreen_qapp, tmp_path, restore_style, monkeypatch
    ):
        notified: list[list[str]] = []
        monkeypatch.setattr(
            settings_mod, "notify_restart", lambda parent, labels: notified.append(list(labels))
        )
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        dialog._nav.setCurrentRow(1)  # Style page
        from _pva.views.style_page import STYLE_SPECS

        spec = next(s for s in STYLE_SPECS if s.restart)
        dialog._style_page._stage((spec.section, spec.key), 12345)

        dialog.save_changes()

        assert notified == [[spec.label]]

    def test_notify_restart_not_called_for_a_non_restart_key(
        self, offscreen_qapp, tmp_path, restore_style, monkeypatch
    ):
        notified: list[list[str]] = []
        monkeypatch.setattr(
            settings_mod, "notify_restart", lambda parent, labels: notified.append(list(labels))
        )
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        dialog._stage("tracer.n", 42)

        dialog.save_changes()

        assert notified == []

    def test_save_changes_notify_false_never_calls_notify_restart(
        self, offscreen_qapp, tmp_path, restore_style, monkeypatch
    ):
        notified: list[list[str]] = []
        monkeypatch.setattr(
            settings_mod, "notify_restart", lambda parent, labels: notified.append(list(labels))
        )
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        dialog._nav.setCurrentRow(1)
        from _pva.views.style_page import STYLE_SPECS

        spec = next(s for s in STYLE_SPECS if s.restart)
        dialog._style_page._stage((spec.section, spec.key), 12345)

        dialog.save_changes(notify=False)

        assert notified == []

    def test_close_event_save_with_pending_restart_edit_shows_the_notice(
        self, offscreen_qapp, tmp_path, restore_style, monkeypatch
    ):
        """Choosing "Save" in the Settings window's own close prompt
        keeps the app running, so the restart notice must still show
        (``closeEvent`` -> ``confirm_close()`` -> default
        ``notify=True``)."""
        from PySide6.QtGui import QCloseEvent
        from _pva.views.style_page import STYLE_SPECS

        notified: list[list[str]] = []
        monkeypatch.setattr(
            settings_mod,
            "notify_restart",
            lambda parent, labels: notified.append(list(labels)),
        )
        monkeypatch.setattr(settings_mod, "ask_settings_discard", lambda parent: "save")
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        spec = next(s for s in STYLE_SPECS if s.restart)
        dialog._style_page._stage((spec.section, spec.key), 12345)

        event = QCloseEvent()
        dialog.closeEvent(event)

        assert event.isAccepted() is True
        assert notified == [[spec.label]]

    def test_confirm_close_notify_false_never_shows_the_notice(
        self, offscreen_qapp, tmp_path, restore_style, monkeypatch
    ):
        """The app-exit path (``confirm_close(notify=False)``) must
        never pop the restart notice, even with a pending
        ``restart=True`` Style edit saved."""
        from _pva.views.style_page import STYLE_SPECS

        notified: list[list[str]] = []
        monkeypatch.setattr(
            settings_mod,
            "notify_restart",
            lambda parent, labels: notified.append(list(labels)),
        )
        monkeypatch.setattr(settings_mod, "ask_settings_discard", lambda parent: "save")
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        spec = next(s for s in STYLE_SPECS if s.restart)
        dialog._style_page._stage((spec.section, spec.key), 12345)

        assert dialog.confirm_close(notify=False) is True

        assert notified == []


# ---------------------------------------------------------------------------
# Nav + Style/Shortcuts pages
# ---------------------------------------------------------------------------


class TestSettingsNav:
    def test_nav_rows_match_settings_pages(self, offscreen_qapp, tmp_path):
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        labels = [dialog._nav.item(i).text() for i in range(dialog._nav.count())]
        assert labels == list(settings_pages())

    def test_nav_rows_have_explicit_token_height(self, offscreen_qapp, tmp_path):
        # QSS ::item padding does not grow the delegate's row, so the row
        # height is pinned from METRICS (boxes otherwise overlap).
        dialog = SettingsDialog(Settings(path=tmp_path / "settings.yaml"))
        heights = {
            dialog._nav.item(i).sizeHint().height() for i in range(dialog._nav.count())
        }
        assert heights == {int(style.METRICS["settings_nav_row_h"])}

    def test_switching_nav_changes_stacked_index(self, offscreen_qapp, tmp_path):
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        assert dialog._pages.currentIndex() == 0
        dialog._nav.setCurrentRow(1)
        assert dialog._pages.currentIndex() == 1
        dialog._nav.setCurrentRow(2)
        assert dialog._pages.currentIndex() == 2
        dialog._nav.setCurrentRow(3)
        assert dialog._pages.currentIndex() == 3

    def test_restore_defaults_disabled_only_on_shortcuts(self, offscreen_qapp, tmp_path):
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        dialog._nav.setCurrentRow(0)
        assert dialog._restore_button.isEnabled()
        dialog._nav.setCurrentRow(1)
        assert dialog._restore_button.isEnabled()
        dialog._nav.setCurrentRow(2)
        assert dialog._restore_button.isEnabled()
        dialog._nav.setCurrentRow(3)
        assert not dialog._restore_button.isEnabled()

    def test_style_restore_goes_through_style_page(
        self, offscreen_qapp, tmp_path, restore_style
    ):
        from _pva.views import style

        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        style.METRICS["pad"] = 999.0
        calls: list[bool] = []
        dialog._style_page.restore_defaults = lambda: calls.append(True)
        dialog._nav.setCurrentRow(1)

        dialog._on_restore_defaults()

        assert calls == [True]

    def test_dialog_size_from_app_tokens(self, offscreen_qapp, tmp_path):
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        assert dialog.size().width() == int(style.APP["settings_width"])
        assert dialog.size().height() == int(style.APP["settings_height"])

    def test_minimum_size_allows_shrinking(self, offscreen_qapp, tmp_path):
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        assert dialog.minimumWidth() <= int(style.APP["settings_min_width"])
        assert dialog.minimumHeight() <= int(style.APP["settings_min_height"])

    def test_wide_page_scrolls_sideways_instead_of_clipping(self, offscreen_qapp, tmp_path):
        # The Shortcuts table is wider than a 480 px window can show;
        # the page must scroll sideways rather than clip its columns.
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        dialog.resize(480, 360)
        dialog.show()
        offscreen_qapp.processEvents()
        dialog._nav.setCurrentRow(settings_pages().index("Shortcuts"))
        offscreen_qapp.processEvents()
        area = dialog._pages.currentWidget()
        assert area.widget().width() > area.viewport().width()
        assert area.horizontalScrollBar().maximum() > 0

    def test_pages_scroll_when_the_window_is_small(self, offscreen_qapp, tmp_path):
        # The Style page's Colors tab carries the most rows of any
        # single tab (STYLE_SPECS), so it is the one guaranteed to
        # overflow a shrunk window and force its wrapping QScrollArea
        # to scroll.
        from _pva.views.style_page import STYLE_TABS

        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        dialog.resize(480, 360)
        dialog.show()
        offscreen_qapp.processEvents()

        dialog._nav.setCurrentRow(settings_pages().index("Style"))
        dialog._style_page._tabs.setCurrentIndex(STYLE_TABS.index("Colors"))
        offscreen_qapp.processEvents()

        scroll_area = dialog._pages.currentWidget()
        assert scroll_area.verticalScrollBar().maximum() > 0

    def test_on_style_applied_forwarded_to_style_page(self, offscreen_qapp, tmp_path):
        settings = Settings(path=tmp_path / "settings.yaml")
        calls: list[bool] = []
        dialog = SettingsDialog(settings, on_style_applied=lambda: calls.append(True))
        assert dialog._style_page._on_style_applied is not None
        dialog._style_page._on_style_applied()
        assert calls == [True]

    def test_plotter_restore_goes_through_plotter_page(
        self, offscreen_qapp, tmp_path, restore_plotter_theme
    ):
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        calls: list[bool] = []
        dialog._plotter_page.restore_defaults = lambda: calls.append(True)
        dialog._nav.setCurrentRow(2)  # Plotter, mirroring the Style-row test above

        dialog._on_restore_defaults()

        assert calls == [True]

    def test_has_pending_includes_plotter_page(
        self, offscreen_qapp, tmp_path, restore_plotter_theme
    ):
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        assert not dialog.has_pending()

        dialog._plotter_page._stage("background", "#123456")

        assert dialog.has_pending()

    def test_save_changes_applies_plotter_page(
        self, offscreen_qapp, tmp_path, restore_plotter_theme
    ):
        from _pva.base import plotter_theme as pt

        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        dialog._plotter_page._stage("background", "#123456")

        dialog.save_changes()

        assert not dialog._plotter_page.has_pending()
        assert pt.plotter_value("background") == "#123456"

    def test_on_plotter_applied_forwarded(
        self, offscreen_qapp, tmp_path, restore_plotter_theme
    ):
        settings = Settings(path=tmp_path / "settings.yaml")
        calls: list[bool] = []
        dialog = SettingsDialog(settings, on_plotter_applied=lambda: calls.append(True))
        assert dialog._plotter_page._on_theme_applied is not None
        dialog._plotter_page._stage("background", "#123456")

        dialog.save_changes()

        assert calls == [True]


# ---------------------------------------------------------------------------
# ConfirmButton
# ---------------------------------------------------------------------------


class TestConfirmButton:
    def test_first_click_arms_second_confirms(self, offscreen_qapp):
        button = ConfirmButton("Delete")
        seen: list[bool] = []
        button.confirmed.connect(lambda: seen.append(True))
        button.click()
        assert button.text() == "Confirm delete"
        assert seen == []
        button.click()
        assert button.text() == "Delete"
        assert seen == [True]

    def test_is_not_auto_default(self, offscreen_qapp):
        # Enter in a sibling editor must never arm a destructive button.
        assert ConfirmButton("Delete").autoDefault() is False

    def test_disarms_on_focus_out(self, offscreen_qapp):
        button = ConfirmButton("Delete")
        button.click()
        assert button.text() == "Confirm delete"
        button.focusOutEvent(QFocusEvent(QFocusEvent.Type.FocusOut))
        assert button.text() == "Delete"

    def test_armed_property_tracks_clicks_and_focus_out(self, offscreen_qapp):
        button = ConfirmButton("Delete")
        assert button.property("armed") is False
        button.click()
        assert button.property("armed") is True
        button.click()
        assert button.property("armed") is False
        button.click()
        assert button.property("armed") is True
        button.focusOutEvent(QFocusEvent(QFocusEvent.Type.FocusOut))
        assert button.property("armed") is False


# ---------------------------------------------------------------------------
# Chrome role properties / layout spacing (chrome.qss)
# ---------------------------------------------------------------------------


class TestChromeRolesAndSpacing:
    def test_every_error_label_has_the_error_role(self, offscreen_qapp, tmp_path):
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        assert dialog._error_labels
        for label in dialog._error_labels.values():
            assert label.property("role") == "error"

    def test_namespace_pages_report_configured_spacing_and_margins(
        self, offscreen_qapp, tmp_path
    ):
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        page = dialog._tabs.widget(0)
        form = page.layout()
        assert form.verticalSpacing() == int(style.METRICS["form_row_spacing"])
        assert form.horizontalSpacing() == int(style.METRICS["form_label_spacing"])
        margin = int(style.METRICS["pane_margin"])
        margins = form.contentsMargins()
        assert (
            margins.left(),
            margins.top(),
            margins.right(),
            margins.bottom(),
        ) == (margin, margin, margin, margin)

    def test_dialog_root_reports_configured_margins(self, offscreen_qapp, tmp_path):
        settings = Settings(path=tmp_path / "settings.yaml")
        dialog = SettingsDialog(settings)
        margin = int(style.METRICS["pane_margin"])
        margins = dialog.layout().contentsMargins()
        assert (
            margins.left(),
            margins.top(),
            margins.right(),
            margins.bottom(),
        ) == (margin, margin, margin, margin)

    def test_groups_tab_path_label_has_the_muted_role(self, offscreen_qapp, tmp_path):
        _save(tmp_path, "My Recipe")
        tab = _GroupsTab(groups_directory=tmp_path)
        tab.refresh()
        path_labels = [
            w
            for w in tab._user_box.findChildren(QLabel)
            if w.property("role") == "muted"
        ]
        assert path_labels
        assert tab._user_layout.verticalSpacing() == int(
            style.METRICS["form_row_spacing"]
        )
        assert tab._user_layout.horizontalSpacing() == int(
            style.METRICS["form_label_spacing"]
        )


# ---------------------------------------------------------------------------
# Groups tab
# ---------------------------------------------------------------------------


class TestGroupsTabFavorites:
    @staticmethod
    def _tab(favorites):
        from _pva.base.paths import groups_dir

        directory = groups_dir()
        directory.mkdir(parents=True, exist_ok=True)
        return directory, _GroupsTab(groups_directory=directory, favorites=favorites)

    def test_star_buttons_reflect_and_toggle_favorites(self, offscreen_qapp):
        from PySide6.QtWidgets import QToolButton

        from _pva.base.favorites import Favorites, template_key
        from _pva.base.templates import stock_groups

        favorites = Favorites(autosave=False)
        directory, tab = self._tab(favorites)
        path = _save(directory, "Mine")
        favorites.add(("group", template_key(path)))
        tab.refresh()

        user_stars = tab._user_box.findChildren(QToolButton)
        stars = [b for b in user_stars if b.toolTip() == "Favorite"]
        assert len(stars) == 1
        assert stars[0].isChecked()
        stars[0].click()
        assert ("group", template_key(path)) not in favorites
        stars[0].click()
        assert ("group", template_key(path)) in favorites

        stock_stars = [
            b for b in tab._stock_box.findChildren(QToolButton) if b.toolTip() == "Favorite"
        ]
        assert len(stock_stars) == len(stock_groups().flat())
        stock_stars[0].click()
        assert any(key.startswith("stock:") for key in favorites.groups)

    def test_rename_rewrites_key_at_same_index(self, offscreen_qapp):
        from _pva.base.favorites import Favorites, template_key

        favorites = Favorites(autosave=False)
        directory, tab = self._tab(favorites)
        path = _save(directory, "Original")
        favorites.add(("node", "Slice"))
        favorites.add(("group", template_key(path)))
        favorites.add(("node", "Tracer"))
        tab.refresh()
        name_edit = next(
            w for w in tab._user_box.findChildren(QLineEdit) if w.text() == "Original"
        )
        name_edit.setText("Renamed")
        name_edit.editingFinished.emit()
        assert favorites.entries[1] == ("group", "user:renamed")
        assert len(favorites) == 3

    def test_delete_removes_key(self, offscreen_qapp):
        from _pva.base.favorites import Favorites, template_key

        favorites = Favorites(autosave=False)
        directory, tab = self._tab(favorites)
        path = _save(directory, "Original")
        favorites.add(("group", template_key(path)))
        tab.refresh()
        button = next(iter(tab._user_box.findChildren(ConfirmButton)))
        button.click()
        button.click()
        assert not path.exists()
        assert len(favorites) == 0

    def test_no_store_means_no_star_buttons(self, offscreen_qapp, tmp_path):
        from PySide6.QtWidgets import QToolButton

        _save(tmp_path, "Mine")
        tab = _GroupsTab(groups_directory=tmp_path)
        tab.refresh()
        assert not [
            b
            for box in (tab._user_box, tab._stock_box)
            for b in box.findChildren(QToolButton)
            if b.toolTip() == "Favorite"
        ]


class TestGroupsTab:
    def test_lists_user_groups_with_paths_and_stock_readonly(
        self, offscreen_qapp, tmp_path
    ):
        path = _save(tmp_path, "My Recipe")
        tab = _GroupsTab(groups_directory=tmp_path)
        tab.refresh()

        names = [w.text() for w in tab._user_box.findChildren(QLineEdit)]
        assert "My Recipe" in names
        path_labels = [
            w.text()
            for w in tab._user_box.findChildren(QLabel)
            if str(path) in w.text()
        ]
        assert path_labels

        stock_labels = [w.text() for w in tab._stock_box.findChildren(QLabel)]
        assert "Slices / Radial Slice" in stock_labels
        assert "Tracing / Trace Forward" in stock_labels

    def test_nested_user_template_shows_own_name_and_full_path(
        self, offscreen_qapp, tmp_path
    ):
        sub = tmp_path / "Readers"
        sub.mkdir()
        path = _save(sub, "Nested Recipe")
        tab = _GroupsTab(groups_directory=tmp_path)
        tab.refresh()

        names = [w.text() for w in tab._user_box.findChildren(QLineEdit)]
        assert names == ["Nested Recipe"]
        path_labels = [
            w.text()
            for w in tab._user_box.findChildren(QLabel)
            if str(path) in w.text()
        ]
        assert path_labels

    def test_nested_inline_rename_keeps_the_file_in_its_subfolder(
        self, offscreen_qapp, tmp_path
    ):
        sub = tmp_path / "Readers"
        sub.mkdir()
        path = _save(sub, "Original")
        tab = _GroupsTab(groups_directory=tmp_path)
        tab.refresh()
        seen: list[bool] = []
        tab.changed.connect(lambda: seen.append(True))

        name_edit = next(
            w for w in tab._user_box.findChildren(QLineEdit) if w.text() == "Original"
        )
        name_edit.setText("Renamed")
        name_edit.editingFinished.emit()

        assert seen == [True]
        assert (sub / "renamed.pyvt").exists()
        assert not path.exists()

    def test_no_user_groups_shows_placeholder(self, offscreen_qapp, tmp_path):
        tab = _GroupsTab(groups_directory=tmp_path)
        tab.refresh()
        labels = [w.text() for w in tab._user_box.findChildren(QLabel)]
        assert any("No saved groups" in text for text in labels)

    def test_inline_rename_updates_file_and_emits_changed(
        self, offscreen_qapp, tmp_path
    ):
        path = _save(tmp_path, "Original")
        tab = _GroupsTab(groups_directory=tmp_path)
        tab.refresh()
        seen: list[bool] = []
        tab.changed.connect(lambda: seen.append(True))

        name_edit = next(
            w for w in tab._user_box.findChildren(QLineEdit) if w.text() == "Original"
        )
        name_edit.setText("Renamed")
        name_edit.editingFinished.emit()

        assert seen == [True]
        assert (tmp_path / "renamed.pyvt").exists()
        assert not path.exists()

    def test_unchanged_rename_is_a_noop(self, offscreen_qapp, tmp_path):
        path = _save(tmp_path, "Original")
        tab = _GroupsTab(groups_directory=tmp_path)
        tab.refresh()
        seen: list[bool] = []
        tab.changed.connect(lambda: seen.append(True))

        name_edit = next(
            w for w in tab._user_box.findChildren(QLineEdit) if w.text() == "Original"
        )
        name_edit.editingFinished.emit()  # unchanged text

        assert seen == []
        assert path.exists()

    def test_collision_shows_hint_and_restores_text(self, offscreen_qapp, tmp_path):
        _save(tmp_path, "Alpha")
        beta = _save(tmp_path, "Beta")
        tab = _GroupsTab(groups_directory=tmp_path)
        tab.refresh()  # build the rows first
        tab.show()  # then show -- isVisible() needs a shown ancestor

        name_edit = next(
            w for w in tab._user_box.findChildren(QLineEdit) if w.text() == "Beta"
        )
        name_edit.setText("Alpha")
        name_edit.editingFinished.emit()

        assert name_edit.text() == "Beta"  # restored
        assert beta.exists()
        visible_errors = [
            lbl.text()
            for lbl in tab._user_box.findChildren(QLabel)
            if lbl.isVisible() and lbl.text()
        ]
        assert any("already exists" in text for text in visible_errors)

    def test_delete_is_two_step(self, offscreen_qapp, tmp_path):
        path = _save(tmp_path, "Original")
        tab = _GroupsTab(groups_directory=tmp_path)
        tab.refresh()
        seen: list[bool] = []
        tab.changed.connect(lambda: seen.append(True))

        button = next(iter(tab._user_box.findChildren(ConfirmButton)))
        button.click()
        assert path.exists()  # armed only
        assert seen == []
        button.click()
        assert not path.exists()
        assert seen == [True]

    def test_delete_of_a_file_removed_behind_the_tab_shows_hint_and_logs(
        self, offscreen_qapp, tmp_path
    ):
        path = _save(tmp_path, "Original")
        logs: list[tuple[str, bool]] = []
        tab = _GroupsTab(
            groups_directory=tmp_path,
            log=lambda message, ok: logs.append((message, ok)),
        )
        tab.refresh()
        tab.show()  # after refresh -- isVisible() needs a shown ancestor
        seen: list[bool] = []
        tab.changed.connect(lambda: seen.append(True))

        path.unlink()  # removed on disk without going through the tab
        button = next(iter(tab._user_box.findChildren(ConfirmButton)))
        button.click()
        button.click()  # armed, then confirmed -> delete_template raises

        assert seen == []  # not treated as a successful delete
        error = tab._error_labels[path]
        assert error.isVisible()
        assert error.text()
        assert logs and logs[-1][1] is False
