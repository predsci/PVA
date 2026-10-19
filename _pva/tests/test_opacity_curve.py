"""Tests for ``views/opacity_curve.py`` (pyvista-free, offscreen)."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest

from _pva.base.errors import ValidationError
from _pva.views.opacity_curve import MIN_GAP, OpacityCurve


@pytest.fixture
def curve(offscreen_qapp) -> OpacityCurve:
    widget = OpacityCurve()
    widget.resize(400, 300)
    widget.show()
    return widget


def _record(curve: OpacityCurve) -> list[int]:
    seen: list[int] = []
    curve.changed.connect(lambda: seen.append(1))
    return seen


class TestPointsApi:
    def test_default_is_a_linear_ramp(self, curve) -> None:
        assert curve.points() == ((0.0, 0.0), (1.0, 1.0))
        assert curve.interp() == "linear"

    def test_set_points_validates_and_emits_once(self, curve) -> None:
        seen = _record(curve)
        curve.set_points([(0.0, 1.0), (0.5, 0.2), (1.0, 0.0)])
        assert curve.points() == ((0.0, 1.0), (0.5, 0.2), (1.0, 0.0))
        curve.set_points([(0.0, 1.0), (0.5, 0.2), (1.0, 0.0)])
        assert len(seen) == 1
        with pytest.raises(ValidationError):
            curve.set_points([(0.2, 0.0), (1.0, 1.0)])

    def test_set_interp(self, curve) -> None:
        seen = _record(curve)
        curve.set_interp("step")
        curve.set_interp("step")
        assert curve.interp() == "step" and len(seen) == 1
        with pytest.raises(ValueError):
            curve.set_interp("cubic")

    def test_function_samples_the_curve(self, curve) -> None:
        curve.set_points([(0.0, 0.0), (1.0, 1.0)])
        assert np.allclose(curve.function("f").sample(3), [0.0, 0.5, 1.0])


class TestCoordinates:
    def test_round_trip_and_clamping(self, curve) -> None:
        pos = curve.to_widget(0.25, 0.75)
        x, y = curve.from_widget(pos)
        assert (x, y) == pytest.approx((0.25, 0.75))
        assert curve.from_widget(QPointF(-50, 999)) == (0.0, 0.0)
        assert curve.from_widget(QPointF(9999, -10)) == (1.0, 1.0)

    def test_point_at_hits_the_nearest_point_only(self, curve) -> None:
        assert curve.point_at(curve.to_widget(0.0, 0.0)) == 0
        assert curve.point_at(curve.to_widget(1.0, 1.0) + QPointF(2, 2)) == 1
        assert curve.point_at(curve.to_widget(0.5, 0.5)) is None


class TestEditing:
    def test_add_point_inserts_in_order(self, curve) -> None:
        seen = _record(curve)
        assert curve.add_point(0.5, 0.8) == 1
        assert curve.add_point(0.25, 0.1) == 1
        assert [p[0] for p in curve.points()] == [0.0, 0.25, 0.5, 1.0]
        assert len(seen) == 2

    @pytest.mark.parametrize("x", [0.0, 1.0, 0.0 + MIN_GAP / 2])
    def test_add_point_refused_at_the_ends(self, curve, x) -> None:
        assert curve.add_point(x, 0.5) is None
        assert len(curve.points()) == 2

    def test_add_point_refused_on_top_of_a_point(self, curve) -> None:
        curve.add_point(0.5, 0.5)
        assert curve.add_point(0.5 + MIN_GAP / 2, 0.9) is None

    def test_endpoints_lock_x_but_move_y(self, curve) -> None:
        seen = _record(curve)
        assert curve.move_point(0, 0.4, 0.7)
        assert curve.points()[0] == (0.0, 0.7)
        assert curve.move_point(1, 0.2, 0.3)
        assert curve.points()[-1] == (1.0, 0.3)
        assert not curve.move_point(1, 0.2, 0.3)
        assert len(seen) == 2

    def test_interior_point_stays_between_neighbors(self, curve) -> None:
        curve.set_points([(0.0, 0.0), (0.3, 0.5), (0.6, 0.5), (1.0, 1.0)])
        curve.move_point(1, 0.9, 2.0)
        x, y = curve.points()[1]
        assert x < 0.6 and y == 1.0
        curve.move_point(2, 0.0, -1.0)
        x2, y2 = curve.points()[2]
        assert x2 > x and y2 == 0.0

    def test_remove_only_interior_points(self, curve) -> None:
        curve.add_point(0.5, 0.5)
        assert not curve.remove_point(0)
        assert not curve.remove_point(2)
        assert not curve.remove_point(9)
        assert curve.remove_point(1)
        assert len(curve.points()) == 2


class TestMouse:
    def test_drag_moves_a_point(self, curve) -> None:
        curve.add_point(0.5, 0.5)
        start = curve.to_widget(0.5, 0.5)
        end = curve.to_widget(0.6, 0.9)
        QTest.mousePress(
            curve, Qt.MouseButton.LeftButton, pos=start.toPoint()
        )
        QTest.mouseMove(curve, end.toPoint())
        QTest.mouseRelease(curve, Qt.MouseButton.LeftButton, pos=end.toPoint())
        x, y = curve.points()[1]
        assert (x, y) == pytest.approx((0.6, 0.9), abs=0.01)

    def test_double_click_adds_a_point(self, curve) -> None:
        target = curve.to_widget(0.4, 0.6).toPoint()
        QTest.mouseDClick(curve, Qt.MouseButton.LeftButton, pos=target)
        assert len(curve.points()) == 3
        assert curve.points()[1][0] == pytest.approx(0.4, abs=0.01)

    def test_right_click_deletes_an_interior_point_only(self, curve) -> None:
        curve.add_point(0.5, 0.5)
        QTest.mouseClick(
            curve, Qt.MouseButton.RightButton, pos=curve.to_widget(0.5, 0.5).toPoint()
        )
        assert len(curve.points()) == 2
        QTest.mouseClick(
            curve, Qt.MouseButton.RightButton, pos=curve.to_widget(0.0, 0.0).toPoint()
        )
        assert len(curve.points()) == 2


class TestPaint:
    def test_paints_with_and_without_a_strip(self, curve) -> None:
        curve.set_clim((-2.0, 5.0))
        curve.add_point(0.5, 0.4)
        before = curve.grab().toImage()
        ramp = np.linspace(0.0, 1.0, 16)
        curve.set_colormap(np.stack([ramp, ramp, ramp, np.ones(16)], axis=1))
        with_strip = curve.grab().toImage()
        assert isinstance(with_strip, QImage) and not with_strip.isNull()
        assert with_strip != before
        curve.set_colormap(None)
        curve.set_clim(None)
        assert not curve.grab().toImage().isNull()


def _hover(curve: OpacityCurve, point: QPointF) -> None:
    QTest.mouseMove(curve, point.toPoint())


class TestHover:
    def test_none_before_move_and_after_leave(self, curve) -> None:
        assert curve.hover_coords() is None
        _hover(curve, curve.to_widget(0.3, 0.7))
        assert curve.hover_coords() is not None
        curve.leaveEvent(QEvent(QEvent.Type.Leave))
        assert curve.hover_coords() is None

    def test_reports_curve_coordinates_inside_the_plot(self, curve) -> None:
        _hover(curve, curve.to_widget(0.3, 0.7))
        assert curve.hover_coords() == pytest.approx((0.3, 0.7), abs=0.01)

    def test_none_outside_the_plot(self, curve) -> None:
        _hover(curve, QPointF(1.0, 1.0))
        assert curve.hover_coords() is None

    def test_snaps_to_a_nearby_point(self, curve) -> None:
        curve.add_point(0.5, 0.5)
        _hover(curve, curve.to_widget(0.5, 0.5) + QPointF(3, 2))
        assert curve.hover_coords() == (0.5, 0.5)

    def test_dragging_reports_the_dragged_point(self, curve) -> None:
        curve.add_point(0.5, 0.5)
        start = curve.to_widget(0.5, 0.5).toPoint()
        QTest.mousePress(curve, Qt.MouseButton.LeftButton, pos=start)
        _hover(curve, curve.to_widget(0.6, 0.9))
        assert curve.hover_coords() == curve.points()[1]
        QTest.mouseRelease(curve, Qt.MouseButton.LeftButton)

    def test_readout_text(self) -> None:
        assert OpacityCurve.readout_text(0.5, 0.25) == "0.500, 0.250"


class TestSelection:
    def test_press_selects_and_empty_press_clears(self, curve) -> None:
        curve.add_point(0.5, 0.5)
        seen: list[int] = []
        curve.selectionChanged.connect(lambda: seen.append(1))
        QTest.mouseClick(
            curve, Qt.MouseButton.LeftButton, pos=curve.to_widget(0.5, 0.5).toPoint()
        )
        assert curve.selected() == 1 and len(seen) == 1
        QTest.mouseClick(
            curve, Qt.MouseButton.LeftButton, pos=curve.to_widget(0.25, 0.9).toPoint()
        )
        assert curve.selected() is None and len(seen) == 2

    def test_double_click_selects_the_new_point(self, curve) -> None:
        QTest.mouseDClick(
            curve, Qt.MouseButton.LeftButton, pos=curve.to_widget(0.4, 0.6).toPoint()
        )
        assert curve.selected() == 1

    def test_set_selected_ignores_unknown_index(self, curve) -> None:
        curve.set_selected(9)
        assert curve.selected() is None

    @pytest.mark.parametrize("key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace])
    def test_delete_keys_remove_the_selected_interior_point(self, curve, key) -> None:
        curve.add_point(0.5, 0.5)
        curve.set_selected(1)
        QTest.keyClick(curve, key)
        assert len(curve.points()) == 2 and curve.selected() is None

    def test_delete_on_an_endpoint_or_nothing_is_a_no_op(self, curve) -> None:
        curve.add_point(0.5, 0.5)
        before = curve.points()
        QTest.keyClick(curve, Qt.Key.Key_Delete)
        curve.set_selected(0)
        QTest.keyClick(curve, Qt.Key.Key_Delete)
        assert curve.points() == before

    def test_remove_and_set_points_clear_selection(self, curve) -> None:
        curve.add_point(0.5, 0.5)
        curve.set_selected(1)
        curve.remove_point(1)
        assert curve.selected() is None
        curve.add_point(0.5, 0.5)
        curve.set_selected(1)
        curve.set_points([(0.0, 0.0), (0.2, 0.3), (1.0, 1.0)])
        assert curve.selected() is None


class TestReadoutPaintAndTokens:
    def test_grab_with_selection_and_hover(self, curve) -> None:
        curve.add_point(0.5, 0.5)
        plain = curve.grab().toImage()
        curve.set_selected(1)
        selected = curve.grab().toImage()
        assert not selected.isNull() and selected != plain
        _hover(curve, curve.to_widget(0.25, 0.25))
        assert curve.grab().toImage() != selected

    def test_hit_radius_comes_from_the_metrics(self, curve) -> None:
        from _pva.views import style

        curve.add_point(0.5, 0.5)
        off = curve.to_widget(0.5, 0.5) + QPointF(5, 0)
        assert curve.point_at(off) == 1
        old = style.METRICS["curve_hit_r"]
        style.METRICS["curve_hit_r"] = 1.0
        try:
            assert curve.point_at(off) is None
        finally:
            style.METRICS["curve_hit_r"] = old
