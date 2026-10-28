"""Tests for ``views/colormap_strip.py`` (pyvista-free, offscreen)."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtTest import QTest

from _pva.base.errors import ValidationError
from _pva.views.colormap_strip import MIN_GAP, ColormapStrip


@pytest.fixture
def strip(offscreen_qapp) -> ColormapStrip:
    widget = ColormapStrip()
    widget.resize(400, 200)
    widget.show()
    return widget


def _record(strip: ColormapStrip) -> list[int]:
    seen: list[int] = []
    strip.changed.connect(lambda: seen.append(1))
    return seen


def _at(strip: ColormapStrip, x: float) -> QPointF:
    return QPointF(strip.to_widget(x), strip.track_y())


class TestStopsApi:
    def test_default_is_black_to_white(self, strip) -> None:
        assert strip.stops() == ((0.0, "#000000"), (1.0, "#ffffff"))
        assert strip.interp() == "linear"

    def test_set_stops_validates_and_emits_once(self, strip) -> None:
        seen = _record(strip)
        stops = [(0.0, "red"), (0.5, "#00ff00"), (1.0, "blue")]
        strip.set_stops(stops)
        assert strip.stops() == ((0.0, "#ff0000"), (0.5, "#00ff00"), (1.0, "#0000ff"))
        strip.set_stops(stops)
        assert len(seen) == 1
        with pytest.raises(ValidationError):
            strip.set_stops([(0.2, "red"), (1.0, "blue")])

    def test_set_interp(self, strip) -> None:
        seen = _record(strip)
        strip.set_interp("step")
        strip.set_interp("step")
        assert strip.interp() == "step" and len(seen) == 1
        with pytest.raises(ValueError):
            strip.set_interp("cubic")

    def test_colormap_samples_the_gradient(self, strip) -> None:
        cmap = strip.colormap("f")
        assert cmap.name == "f"
        assert np.allclose(cmap.sample(3)[:, 0], [0.0, 0.5, 1.0])


class TestCoordinates:
    def test_round_trip_and_clamping(self, strip) -> None:
        x = strip.from_widget(QPointF(strip.to_widget(0.25), 10))
        assert x == pytest.approx(0.25)
        assert strip.from_widget(QPointF(-50, 0)) == 0.0
        assert strip.from_widget(QPointF(9999, 0)) == 1.0

    def test_stop_at_hits_the_nearest_marker_only(self, strip) -> None:
        assert strip.stop_at(_at(strip, 0.0)) == 0
        assert strip.stop_at(_at(strip, 1.0) + QPointF(2, 2)) == 1
        assert strip.stop_at(_at(strip, 0.5)) is None
        assert strip.stop_at(QPointF(strip.to_widget(0.0), 5)) is None


class TestEditing:
    def test_add_stop_inserts_in_order(self, strip) -> None:
        seen = _record(strip)
        assert strip.add_stop(0.5, "red") == 1
        assert strip.add_stop(0.25, "#00FF00") == 1
        assert [s[0] for s in strip.stops()] == [0.0, 0.25, 0.5, 1.0]
        assert strip.stops()[1][1] == "#00ff00"
        assert len(seen) == 2

    @pytest.mark.parametrize("x", [0.0, 1.0, MIN_GAP / 2, 1.0 - MIN_GAP / 2])
    def test_add_stop_refused_at_the_ends(self, strip, x) -> None:
        assert strip.add_stop(x) is None
        assert len(strip.stops()) == 2

    def test_add_stop_refused_on_top_of_a_stop(self, strip) -> None:
        strip.add_stop(0.5)
        assert strip.add_stop(0.5 + MIN_GAP / 2) is None

    def test_added_stop_inherits_the_gradient_color(self, strip) -> None:
        expected = strip.colormap().color_at(0.5)
        strip.add_stop(0.5)
        assert strip.stops()[1] == (0.5, expected)

    def test_endpoints_lock_x(self, strip) -> None:
        seen = _record(strip)
        assert not strip.move_stop(0, 0.4)
        assert not strip.move_stop(1, 0.2)
        assert strip.stops()[0][0] == 0.0 and strip.stops()[-1][0] == 1.0
        assert seen == []

    def test_interior_stop_stays_between_neighbors(self, strip) -> None:
        strip.set_stops([(0.0, "red"), (0.3, "green"), (0.6, "blue"), (1.0, "white")])
        assert strip.move_stop(1, 0.9)
        assert strip.stops()[1][0] < 0.6
        strip.move_stop(2, 0.0)
        assert strip.stops()[2][0] > strip.stops()[1][0]
        assert not strip.move_stop(2, 0.0)

    def test_set_color_normalizes_and_refuses_junk(self, strip) -> None:
        seen = _record(strip)
        assert strip.set_color(0, "Red")
        assert strip.stops()[0] == (0.0, "#ff0000")
        assert not strip.set_color(0, "#FF0000")
        assert len(seen) == 1
        with pytest.raises(ValidationError):
            strip.set_color(0, "nope")
        assert strip.stops()[0] == (0.0, "#ff0000")

    def test_remove_only_interior_stops(self, strip) -> None:
        strip.add_stop(0.5)
        assert not strip.remove_stop(0)
        assert not strip.remove_stop(2)
        assert not strip.remove_stop(9)
        assert strip.remove_stop(1)
        assert len(strip.stops()) == 2


class TestMouse:
    def test_drag_moves_a_stop(self, strip) -> None:
        strip.add_stop(0.5, "red")
        start = _at(strip, 0.5).toPoint()
        end = _at(strip, 0.7).toPoint()
        QTest.mousePress(strip, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(strip, end)
        QTest.mouseRelease(strip, Qt.MouseButton.LeftButton, pos=end)
        assert strip.stops()[1][0] == pytest.approx(0.7, abs=0.01)
        assert strip.stops()[1][1] == "#ff0000"

    def test_double_click_adds_and_selects_a_stop(self, strip) -> None:
        target = QPointF(strip.to_widget(0.4), strip.strip_rect().center().y()).toPoint()
        QTest.mouseDClick(strip, Qt.MouseButton.LeftButton, pos=target)
        assert len(strip.stops()) == 3
        assert strip.stops()[1][0] == pytest.approx(0.4, abs=0.01)
        assert strip.selected() == 1

    def test_double_click_on_a_stop_emits_stop_activated(self, strip) -> None:
        strip.add_stop(0.5)
        seen: list[int] = []
        strip.stopActivated.connect(seen.append)
        QTest.mouseDClick(strip, Qt.MouseButton.LeftButton, pos=_at(strip, 0.5).toPoint())
        assert seen == [1]
        assert len(strip.stops()) == 3

    def test_right_click_deletes_an_interior_stop_only(self, strip) -> None:
        strip.add_stop(0.5)
        QTest.mouseClick(strip, Qt.MouseButton.RightButton, pos=_at(strip, 0.5).toPoint())
        assert len(strip.stops()) == 2
        QTest.mouseClick(strip, Qt.MouseButton.RightButton, pos=_at(strip, 0.0).toPoint())
        assert len(strip.stops()) == 2


class TestPaint:
    def test_paints_the_gradient_and_the_lightness_band(self, strip) -> None:
        image = strip.grab().toImage()
        assert isinstance(image, QImage) and not image.isNull()
        gradient = strip.strip_rect()
        gray = strip.lightness_rect()
        y_grad = int(gradient.center().y())
        y_gray = int(gray.center().y())
        left = int(gradient.left()) + 3
        right = int(gradient.right()) - 3
        dark = image.pixelColor(left, y_gray)
        light = image.pixelColor(right, y_gray)
        assert dark.red() == dark.green() == dark.blue()
        assert light.red() == light.green() == light.blue()
        assert light.red() > dark.red() + 150
        assert image.pixelColor(left, y_grad).red() < image.pixelColor(right, y_grad).red()

    def test_follows_the_stops(self, strip) -> None:
        before = strip.grab().toImage()
        strip.set_stops([(0.0, "#ff0000"), (1.0, "#0000ff")])
        image = strip.grab().toImage()
        gradient = strip.strip_rect()
        color = image.pixelColor(int(gradient.left()) + 3, int(gradient.center().y()))
        assert color.red() > 200 and color.blue() < 60
        assert image != before


def _hover(strip: ColormapStrip, point: QPointF) -> None:
    event = QMouseEvent(
        QEvent.Type.MouseMove,
        point,
        strip.mapToGlobal(point),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    strip.mouseMoveEvent(event)


class TestHover:
    def test_none_before_move_and_after_leave(self, strip) -> None:
        assert strip.hover_coords() is None
        _hover(strip, QPointF(strip.to_widget(0.3), strip.strip_rect().center().y()))
        assert strip.hover_coords() is not None
        strip.leaveEvent(QEvent(QEvent.Type.Leave))
        assert strip.hover_coords() is None

    def test_reports_the_gradient_color_under_the_cursor(self, strip) -> None:
        _hover(strip, QPointF(strip.to_widget(0.3), strip.strip_rect().center().y()))
        x, color = strip.hover_coords()
        assert x == pytest.approx(0.3, abs=0.01)
        assert color == strip.colormap().color_at(x)

    def test_none_outside_the_bands(self, strip) -> None:
        _hover(strip, QPointF(1.0, 1.0))
        assert strip.hover_coords() is None

    def test_snaps_to_a_nearby_stop(self, strip) -> None:
        strip.add_stop(0.5, "#123456")
        _hover(strip, _at(strip, 0.5) + QPointF(3, 2))
        assert strip.hover_coords() == (0.5, "#123456")

    def test_dragging_reports_the_dragged_stop(self, strip) -> None:
        strip.add_stop(0.5, "#123456")
        QTest.mousePress(strip, Qt.MouseButton.LeftButton, pos=_at(strip, 0.5).toPoint())
        _hover(strip, _at(strip, 0.6))
        assert strip.hover_coords() == strip.stops()[1]
        QTest.mouseRelease(strip, Qt.MouseButton.LeftButton)

    def test_readout_text(self) -> None:
        assert ColormapStrip.readout_text(0.42, "#3fa7d6") == "0.420  #3fa7d6"


class TestSelection:
    def test_press_selects_and_empty_press_clears(self, strip) -> None:
        strip.add_stop(0.5)
        seen: list[int] = []
        strip.selectionChanged.connect(lambda: seen.append(1))
        QTest.mouseClick(strip, Qt.MouseButton.LeftButton, pos=_at(strip, 0.5).toPoint())
        assert strip.selected() == 1 and len(seen) == 1
        QTest.mouseClick(strip, Qt.MouseButton.LeftButton, pos=_at(strip, 0.25).toPoint())
        assert strip.selected() is None and len(seen) == 2

    def test_set_selected_ignores_unknown_index(self, strip) -> None:
        strip.set_selected(9)
        assert strip.selected() is None

    @pytest.mark.parametrize("key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace])
    def test_delete_keys_remove_the_selected_interior_stop(self, strip, key) -> None:
        strip.add_stop(0.5)
        strip.set_selected(1)
        QTest.keyClick(strip, key)
        assert len(strip.stops()) == 2 and strip.selected() is None

    def test_delete_on_an_endpoint_or_nothing_is_a_no_op(self, strip) -> None:
        strip.add_stop(0.5)
        before = strip.stops()
        QTest.keyClick(strip, Qt.Key.Key_Delete)
        strip.set_selected(0)
        QTest.keyClick(strip, Qt.Key.Key_Delete)
        assert strip.stops() == before

    def test_remove_and_set_stops_clear_selection(self, strip) -> None:
        strip.add_stop(0.5)
        strip.set_selected(1)
        strip.remove_stop(1)
        assert strip.selected() is None
        strip.add_stop(0.5)
        strip.set_selected(1)
        strip.set_stops([(0.0, "red"), (0.2, "green"), (1.0, "blue")])
        assert strip.selected() is None


class TestPaintStatesAndTokens:
    def test_grab_with_selection_and_hover(self, strip) -> None:
        strip.add_stop(0.5, "#00ff00")
        plain = strip.grab().toImage()
        strip.set_selected(1)
        selected = strip.grab().toImage()
        assert not selected.isNull() and selected != plain
        _hover(strip, QPointF(strip.to_widget(0.25), strip.strip_rect().center().y()))
        assert strip.grab().toImage() != selected

    def test_hit_radius_comes_from_the_metrics(self, strip) -> None:
        from _pva.views import style

        strip.add_stop(0.5)
        off = _at(strip, 0.5) + QPointF(5, 0)
        assert strip.stop_at(off) == 1
        old = style.METRICS["curve_hit_r"]
        style.METRICS["curve_hit_r"] = 1.0
        try:
            assert strip.stop_at(off) is None
        finally:
            style.METRICS["curve_hit_r"] = old
