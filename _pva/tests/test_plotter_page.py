"""Tests for _pva/views/plotter_page.py: the Settings window's Plotter
page.

Imports pyvista through ``base/plotter_theme.py`` (no live VTK render
window is ever built here, so this is safe under the ungated
``offscreen_qapp`` fixture); ``pva_home`` (autouse) and
``restore_plotter_theme`` keep every test off the real user config and
off the live ``pv.global_theme`` singleton.
"""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QComboBox, QToolButton

from _pva.base.plotter_theme import (
    PLOTTER_SPECS,
    PLOTTER_TABS,
    plotter_default,
    plotter_theme_path,
    plotter_value,
)
from _pva.base.settings import SettingKind
from _pva.views.plotter_page import PlotterPage

pytestmark = pytest.mark.usefixtures("restore_plotter_theme")


def _spec(kind):
    return next(s for s in PLOTTER_SPECS if s.kind is kind)


class TestPlotterPageWidgets:
    def test_tabs_and_rows_match_specs(self, offscreen_qapp):
        page = PlotterPage()
        labels = [page._tabs.tabText(i) for i in range(page._tabs.count())]
        assert labels == list(PLOTTER_TABS)
        assert set(page._editors) == {spec.key for spec in PLOTTER_SPECS}

        color_widget, _setter = page._editors[_spec(SettingKind.COLOR).key]
        assert isinstance(color_widget, QToolButton)
        assert color_widget.property("role") == "swatch"

        from superqt.cmap import QColormapComboBox

        cmap_widget, _setter = page._editors[_spec(SettingKind.COLORMAP).key]
        assert isinstance(cmap_widget, QColormapComboBox)

        choice_spec = _spec(SettingKind.CHOICE)
        choice_widget, _setter = page._editors[choice_spec.key]
        assert isinstance(choice_widget, QComboBox)
        assert [
            choice_widget.itemText(i) for i in range(choice_widget.count())
        ] == list(choice_spec.choices)

        for spec in PLOTTER_SPECS:
            widget, _setter = page._editors[spec.key]
            assert widget.toolTip() == spec.doc


class TestPlotterPagePendingModel:
    def test_stage_validates_and_buffers(self, offscreen_qapp):
        logs: list[tuple[str, bool]] = []
        page = PlotterPage(log=lambda message, ok: logs.append((message, ok)))
        key = "background"
        live = plotter_value(key)
        seen: list[bool] = []
        page.pendingChanged.connect(seen.append)

        ok = page._stage(key, "not-a-color")
        assert ok is False
        assert not page.has_pending()
        assert logs and logs[-1][1] is False
        assert page._error_labels[key].text()  # inline error shown

        ok = page._stage(key, "#123456")
        assert ok is True
        assert page.has_pending()
        assert seen == [True]

        page._stage(key, live)
        assert not page.has_pending()
        assert seen == [True, False]

    def test_invalid_value_re_syncs_the_editor_to_the_live_value(self, offscreen_qapp):
        """A rejected edit re-syncs the widget back to the last-good
        (pending-or-live) value -- a numeric row's own spin box, not
        just the COLOR swatch's ``role`` property."""
        page = PlotterPage()
        default = plotter_value("font.size")

        ok = page._stage("font.size", 999)

        assert ok is False
        widget, _setter = page._editors["font.size"]
        assert widget.value() == default

    def test_apply_pending_writes_saves_and_calls_hook(self, offscreen_qapp):
        calls: list[bool] = []
        page = PlotterPage(on_theme_applied=lambda: calls.append(True))

        assert page.apply_pending() is False
        assert calls == []

        page._stage("background", "#123456")
        applied = page.apply_pending()

        assert applied is True
        assert calls == [True]
        assert not page.has_pending()
        assert plotter_value("background") == "#123456"
        assert plotter_theme_path().is_file()

    def test_discard_pending_resyncs(self, offscreen_qapp):
        page = PlotterPage()
        key = "background"
        live = plotter_value(key)
        page._stage(key, "#123456")

        page.discard_pending()

        assert not page.has_pending()
        assert plotter_value(key) == live  # unwritten either way

    def test_restore_defaults_stages_diffs(self, offscreen_qapp):
        from _pva.base.plotter_theme import set_plotter_value

        page = PlotterPage()
        key = "background"
        default = plotter_default(key)
        set_plotter_value(key, "#123456")

        page.restore_defaults()

        assert page.has_pending()
        assert page._pending[key] == default
        assert plotter_value(key) == "#123456"  # unwritten

        page.apply_pending()
        assert plotter_value(key) == default
