"""Tests for _pva/views/menu_corners.py: translucent menu popups behind
the rounded ``QMenu`` chrome (pyvista-free -- uses the ungated
``offscreen_qapp`` fixture).
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMenu, QWidget

from _pva.views import style
from _pva.views.menu_corners import TRANSLUCENT, MenuCorners


class TestInstall:
    def test_install_is_idempotent(self, offscreen_qapp):
        first = MenuCorners.install(offscreen_qapp)
        assert first is not None
        assert MenuCorners.install(offscreen_qapp) is first
        assert first.parent() is offscreen_qapp

    def test_polished_menu_becomes_translucent(self, offscreen_qapp):
        MenuCorners.install(offscreen_qapp)
        menu = QMenu()
        assert not menu.testAttribute(TRANSLUCENT)
        menu.ensurePolished()
        assert menu.testAttribute(TRANSLUCENT)

    def test_submenus_are_covered_too(self, offscreen_qapp):
        MenuCorners.install(offscreen_qapp)
        root = QMenu()
        child = root.addMenu("Child")
        child.ensurePolished()
        assert child.testAttribute(TRANSLUCENT)

    def test_other_widgets_are_left_alone(self, offscreen_qapp):
        MenuCorners.install(offscreen_qapp)
        widget = QWidget()
        widget.ensurePolished()
        assert not widget.testAttribute(TRANSLUCENT)
        assert not widget.testAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)


class TestChrome:
    def test_menu_radius_token_renders(self):
        tokens = style.chrome_tokens()
        assert tokens["menu_radius"] == f"{int(style.METRICS['menu_radius'])}px"
        assert "border-radius: @menu_radius" in style._read_chrome_template()
        radius = float(style.METRICS["menu_radius"])
        assert radius > float(style.METRICS["chrome_radius"])

    def test_apply_chrome_installs_the_filter(self, applied_chrome):
        found = applied_chrome.findChild(MenuCorners, "menu_corners")
        assert found is not None
        menu = QMenu()
        menu.ensurePolished()
        assert menu.testAttribute(TRANSLUCENT)
