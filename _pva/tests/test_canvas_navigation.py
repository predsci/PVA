"""Tests for trackpad/wheel/pinch navigation (``GraphView.wheelEvent``
/ ``viewportEvent``).

Deliberately avoids importing ``_pva.base.nodes.{constructors,
functions, generators, materializers, primitives, snapshot}`` (which
populate ``NODE_REGISTRY`` and pull in pyvista transitively) -- a
plain ``QGraphicsScene`` is enough to exercise ``GraphView`` alone,
mirroring ``test_canvas_background.py``'s use of the ungated
``offscreen_qapp`` fixture.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent, QNativeGestureEvent, QWheelEvent
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView

from _pva.views import style
from _pva.views.canvas.scene import GraphView

_POS = QPointF(0, 0)


def _wheel(
    pixel: tuple[int, int],
    angle: tuple[int, int],
    phase: Qt.ScrollPhase = Qt.ScrollPhase.NoScrollPhase,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
) -> QWheelEvent:
    return QWheelEvent(
        _POS,
        _POS,
        QPoint(*pixel),
        QPoint(*angle),
        Qt.MouseButton.NoButton,
        modifiers,
        phase,
        False,
    )


def _pinch(value: float) -> QNativeGestureEvent:
    from PySide6.QtGui import QPointingDevice

    return QNativeGestureEvent(
        Qt.NativeGestureType.ZoomNativeGesture,
        QPointingDevice.primaryPointingDevice(),
        2,
        _POS,
        _POS,
        _POS,
        value,
        QPointF(),
    )


def _view() -> GraphView:
    scene = QGraphicsScene(-2000, -2000, 4000, 4000)
    view = GraphView(scene)
    view._scene_ref = scene  # keep alive: QGraphicsView does not own the scene
    view.resize(200, 200)
    view.centerOn(0, 0)
    return view


class TestTrackpadScroll:
    def test_trackpad_scroll_pans_not_zooms(self, offscreen_qapp, restore_style):
        view = _view()
        hbar, vbar = view.horizontalScrollBar(), view.verticalScrollBar()
        h0, v0 = hbar.value(), vbar.value()
        view.wheelEvent(_wheel((-12, 30), (-4, 10), phase=Qt.ScrollPhase.ScrollUpdate))
        assert math.isclose(view.transform().m11(), 1.0)
        assert hbar.value() == h0 + 12
        assert vbar.value() == v0 - 30

    def test_trackpad_burst_leaves_scale_untouched(self, offscreen_qapp, restore_style):
        view = _view()
        for _ in range(40):
            view.wheelEvent(_wheel((1, 1), (0, 0), phase=Qt.ScrollPhase.ScrollUpdate))
        for _ in range(10):
            view.wheelEvent(_wheel((1, 1), (0, 0), phase=Qt.ScrollPhase.ScrollMomentum))
        assert math.isclose(view.transform().m11(), 1.0)

    def test_trackpad_without_pixel_delta_pans_by_angle(
        self, offscreen_qapp, restore_style
    ):
        view = _view()
        vbar = view.verticalScrollBar()
        v0 = vbar.value()
        view.wheelEvent(_wheel((0, 0), (0, -20), phase=Qt.ScrollPhase.ScrollUpdate))
        assert vbar.value() == v0 + 20
        assert math.isclose(view.transform().m11(), 1.0)


class TestMouseWheel:
    def test_mouse_wheel_zooms_per_notch(self, offscreen_qapp, restore_style):
        step = float(style.APP["zoom_step"])
        view = _view()
        view.wheelEvent(_wheel((0, 0), (0, 120)))
        assert math.isclose(view.transform().m11(), step)

        view2 = _view()
        view2.wheelEvent(_wheel((0, 0), (0, -120)))
        assert math.isclose(view2.transform().m11(), 1.0 / step)

        view3 = _view()
        view3.wheelEvent(_wheel((0, 0), (0, 60)))
        assert math.isclose(view3.transform().m11(), step**0.5)

    def test_horizontal_only_wheel_is_noop(self, offscreen_qapp, restore_style):
        view = _view()
        hbar, vbar = view.horizontalScrollBar(), view.verticalScrollBar()
        h0, v0 = hbar.value(), vbar.value()
        view.wheelEvent(_wheel((0, 0), (120, 0)))
        assert math.isclose(view.transform().m11(), 1.0)
        assert hbar.value() == h0
        assert vbar.value() == v0


class TestCtrlModifier:
    def test_ctrl_trackpad_scroll_zooms(self, offscreen_qapp, restore_style):
        step = float(style.APP["zoom_step"])
        view = _view()
        hbar, vbar = view.horizontalScrollBar(), view.verticalScrollBar()
        h0, v0 = hbar.value(), vbar.value()
        view.wheelEvent(
            _wheel(
                (0, 0),
                (0, 30),
                phase=Qt.ScrollPhase.ScrollUpdate,
                modifiers=Qt.KeyboardModifier.ControlModifier,
            )
        )
        assert math.isclose(view.transform().m11(), step**0.25)
        assert hbar.value() == h0
        assert vbar.value() == v0

    def test_ctrl_momentum_does_not_zoom(self, offscreen_qapp, restore_style):
        view = _view()
        hbar, vbar = view.horizontalScrollBar(), view.verticalScrollBar()
        h0, v0 = hbar.value(), vbar.value()
        view.wheelEvent(
            _wheel(
                (0, 0),
                (0, 30),
                phase=Qt.ScrollPhase.ScrollMomentum,
                modifiers=Qt.KeyboardModifier.ControlModifier,
            )
        )
        assert math.isclose(view.transform().m11(), 1.0)
        assert hbar.value() == h0
        assert vbar.value() == v0


class TestScrollPansSetting:
    def test_scroll_pans_false_inverts(self, offscreen_qapp, restore_style):
        style.APP["scroll_pans"] = False
        step = float(style.APP["zoom_step"])
        view = _view()
        view.wheelEvent(_wheel((0, 0), (0, 120), phase=Qt.ScrollPhase.ScrollUpdate))
        assert math.isclose(view.transform().m11(), step)

        view2 = _view()
        vbar = view2.verticalScrollBar()
        v0 = vbar.value()
        view2.wheelEvent(
            _wheel(
                (0, 30),
                (0, 0),
                phase=Qt.ScrollPhase.ScrollUpdate,
                modifiers=Qt.KeyboardModifier.ControlModifier,
            )
        )
        assert vbar.value() == v0 - 30
        assert math.isclose(view2.transform().m11(), 1.0)


class TestPinch:
    def test_pinch_zooms_about_view(self, offscreen_qapp, restore_style):
        view = _view()
        assert view.viewportEvent(_pinch(0.5)) is True
        assert math.isclose(view.transform().m11(), 1.5)
        view.viewportEvent(_pinch(-0.25))
        assert math.isclose(view.transform().m11(), 1.5 * 0.75)

    def test_other_native_gesture_falls_through(self, offscreen_qapp, restore_style):
        from PySide6.QtGui import QPointingDevice

        view = _view()
        event = QNativeGestureEvent(
            Qt.NativeGestureType.SwipeNativeGesture,
            QPointingDevice.primaryPointingDevice(),
            2,
            _POS,
            _POS,
            _POS,
            0.0,
            QPointF(),
        )
        view.viewportEvent(event)
        assert math.isclose(view.transform().m11(), 1.0)


class TestZoomStepSetting:
    def test_zoom_step_setting_drives_wheel(self, offscreen_qapp, restore_style):
        style.APP["zoom_step"] = 2.0
        view = _view()
        view.wheelEvent(_wheel((0, 0), (0, 120)))
        assert math.isclose(view.transform().m11(), 2.0)


class TestZoomPercentApi:
    """The canvas bar's zoom API -- ``zoom_percent`` /
    ``set_zoom_percent`` / ``reset_view`` / the ``zoomChanged`` signal
    every scale change (wheel, pinch, or the bar itself) emits."""

    def test_zoom_percent_reads_the_current_scale(self, offscreen_qapp):
        view = _view()
        assert math.isclose(view.zoom_percent(), 100.0)
        view.scale(2.0, 2.0)
        assert math.isclose(view.zoom_percent(), 200.0)

    def test_set_zoom_percent_scales_and_emits(self, offscreen_qapp):
        view = _view()
        received: list[float] = []
        view.zoomChanged.connect(received.append)
        view.set_zoom_percent(200.0)
        assert math.isclose(view.transform().m11(), 2.0)
        assert received and math.isclose(received[-1], 200.0)

    def test_set_zoom_percent_clamps_to_app_bounds(self, offscreen_qapp, restore_style):
        style.APP["zoom_min_pct"] = 10
        style.APP["zoom_max_pct"] = 800
        view = _view()
        view.set_zoom_percent(5.0)
        assert math.isclose(view.transform().m11(), 0.1)
        view.set_zoom_percent(10_000.0)
        assert math.isclose(view.transform().m11(), 8.0)

    def test_wheel_zoom_clamps_to_app_bounds(self, offscreen_qapp, restore_style):
        style.APP["zoom_min_pct"] = 10
        style.APP["zoom_max_pct"] = 800
        view = _view()
        for _ in range(200):
            view.wheelEvent(_wheel((0, 0), (0, 120)))
        assert view.transform().m11() <= 8.0 + 1e-9

    def test_wheel_zoom_emits_zoom_changed(self, offscreen_qapp, restore_style):
        view = _view()
        received: list[float] = []
        view.zoomChanged.connect(received.append)
        view.wheelEvent(_wheel((0, 0), (0, 120)))
        assert received
        assert math.isclose(received[-1], view.zoom_percent())

    def test_pinch_zoom_emits_zoom_changed(self, offscreen_qapp, restore_style):
        view = _view()
        received: list[float] = []
        view.zoomChanged.connect(received.append)
        view.viewportEvent(_pinch(0.5))
        assert received
        assert math.isclose(received[-1], view.zoom_percent())

    def test_reset_view_restores_identity_and_centres_on_items(self, offscreen_qapp):
        from PySide6.QtWidgets import QGraphicsRectItem

        view = _view()
        scene = view.scene()
        rect_item = QGraphicsRectItem(0, 0, 100, 200)
        rect_item.setPos(500, 500)
        scene.addItem(rect_item)
        view.scale(3.0, 3.0)
        view.centerOn(-1000, -1000)

        received: list[float] = []
        view.zoomChanged.connect(received.append)
        view.reset_view()

        assert math.isclose(view.transform().m11(), 1.0)
        expected_center = scene.itemsBoundingRect().center()
        actual_center = view.mapToScene(view.viewport().rect().center())
        assert math.isclose(actual_center.x(), expected_center.x(), abs_tol=1.0)
        assert math.isclose(actual_center.y(), expected_center.y(), abs_tol=1.0)
        assert received and math.isclose(received[-1], 100.0)

    def test_reset_view_with_no_items_centres_on_origin(self, offscreen_qapp):
        view = _view()
        view.scale(3.0, 3.0)
        view.reset_view()
        assert math.isclose(view.transform().m11(), 1.0)
        center = view.mapToScene(view.viewport().rect().center())
        assert math.isclose(center.x(), 0.0, abs_tol=1.0)


class TestFitAll:
    """Commit-history #83, "Fit all" (Canvas tab button / ``Ctrl+Shift+
    =``): ``fitInView`` over the padded items rect, re-clamped to the
    zoom-percent bounds (``fitInView`` bypasses them outright)."""

    def test_fit_all_fits_and_clamps(self, offscreen_qapp, restore_style):
        from PySide6.QtWidgets import QGraphicsRectItem

        style.APP["zoom_min_pct"] = 10
        style.APP["zoom_max_pct"] = 150
        view = _view()
        scene = view.scene()
        item = QGraphicsRectItem(0, 0, 20, 20)
        scene.addItem(item)

        received: list[float] = []
        view.zoomChanged.connect(received.append)
        view.fit_all()

        # The natural fit (a tiny padded item into a 200x200 viewport)
        # overshoots 150 % well past the cap -- confirms the clamp
        # actually fired, not just that the result happens to be small.
        assert view.transform().m11() <= 1.5 + 1e-9
        assert received and math.isclose(received[-1], view.zoom_percent())
        # The clamp's own corrective scale() must stay anchored on the
        # fitted rect's center (AnchorViewCenter), not drift off to
        # wherever the OS cursor happens to be (this view's ordinary
        # wheel/pinch anchor, AnchorUnderMouse).
        expected_center = item.sceneBoundingRect().center()
        actual_center = view.mapToScene(view.viewport().rect().center())
        assert math.isclose(actual_center.x(), expected_center.x(), abs_tol=1.0)
        assert math.isclose(actual_center.y(), expected_center.y(), abs_tol=1.0)

    def test_fit_all_centres_on_the_padded_items_rect(self, offscreen_qapp):
        from PySide6.QtWidgets import QGraphicsRectItem

        view = _view()
        scene = view.scene()
        scene.addItem(QGraphicsRectItem(0, 0, 100, 200))
        view.fit_all()
        expected_center = scene.itemsBoundingRect().center()
        actual_center = view.mapToScene(view.viewport().rect().center())
        assert math.isclose(actual_center.x(), expected_center.x(), abs_tol=1.0)
        assert math.isclose(actual_center.y(), expected_center.y(), abs_tol=1.0)

    def test_fit_all_with_no_items_falls_back_to_identity_reset(
        self, offscreen_qapp
    ):
        view = _view()
        view.scale(3.0, 3.0)
        received: list[float] = []
        view.zoomChanged.connect(received.append)
        view.fit_all()
        assert math.isclose(view.transform().m11(), 1.0)
        center = view.mapToScene(view.viewport().rect().center())
        assert math.isclose(center.x(), 0.0, abs_tol=1.0)
        assert received and math.isclose(received[-1], 100.0)


class TestKeyboardZoom:
    """``zoom_in``/``zoom_out`` step by ``APP["zoom_step"]`` about the
    viewport center (the ``set_zoom_percent`` path, not the cursor),
    clamp to the zoom-percent bounds, and emit ``zoomChanged``."""

    def test_zoom_in_multiplies_by_zoom_step(self, offscreen_qapp, restore_style):
        step = float(style.APP["zoom_step"])
        view = _view()
        received: list[float] = []
        view.zoomChanged.connect(received.append)
        view.zoom_in()
        assert math.isclose(view.transform().m11(), step)
        assert received and math.isclose(received[-1], view.zoom_percent())

    def test_zoom_out_divides_by_zoom_step(self, offscreen_qapp, restore_style):
        step = float(style.APP["zoom_step"])
        view = _view()
        received: list[float] = []
        view.zoomChanged.connect(received.append)
        view.zoom_out()
        assert math.isclose(view.transform().m11(), 1.0 / step)
        assert received and math.isclose(received[-1], view.zoom_percent())

    def test_zoom_in_clamps_to_zoom_max_pct(self, offscreen_qapp, restore_style):
        style.APP["zoom_min_pct"] = 10
        style.APP["zoom_max_pct"] = 800
        view = _view()
        for _ in range(200):
            view.zoom_in()
        assert view.transform().m11() <= 8.0 + 1e-9

    def test_zoom_out_clamps_to_zoom_min_pct(self, offscreen_qapp, restore_style):
        style.APP["zoom_min_pct"] = 10
        style.APP["zoom_max_pct"] = 800
        view = _view()
        for _ in range(200):
            view.zoom_out()
        assert view.transform().m11() >= 0.1 - 1e-9

    def test_zoom_in_preserves_viewport_centre(self, offscreen_qapp, restore_style):
        view = _view()
        view.centerOn(123.0, -45.0)
        before = view.mapToScene(view.viewport().rect().center())
        view.zoom_in()
        after = view.mapToScene(view.viewport().rect().center())
        assert math.isclose(after.x(), before.x(), abs_tol=1.0)
        assert math.isclose(after.y(), before.y(), abs_tol=1.0)

    def test_zoom_out_preserves_viewport_centre(self, offscreen_qapp, restore_style):
        view = _view()
        view.centerOn(123.0, -45.0)
        before = view.mapToScene(view.viewport().rect().center())
        view.zoom_out()
        after = view.mapToScene(view.viewport().rect().center())
        assert math.isclose(after.x(), before.x(), abs_tol=1.0)
        assert math.isclose(after.y(), before.y(), abs_tol=1.0)


class TestFitSelection:
    """Fits the scene's ``selectedItems()`` (union of
    ``sceneBoundingRect()``), capped by ``APP["fit_selection_max_pct"]``
    on top of the ordinary ``zoom_max_pct`` ceiling; falls back to
    ``fit_all`` with nothing selected."""

    def test_fit_selection_centres_on_the_selected_item(
        self, offscreen_qapp, restore_style
    ):
        from PySide6.QtWidgets import QGraphicsRectItem

        # A low cap so the clamp actually fires (a tiny item in a
        # 200x200 viewport naturally overshoots it well past 150 %):
        # the corrective scale() must stay anchored on the fitted
        # rect's center (AnchorViewCenter), not drift off to wherever
        # the OS cursor happens to be (this view's ordinary wheel/
        # pinch anchor, AnchorUnderMouse).
        style.APP["zoom_min_pct"] = 10
        style.APP["zoom_max_pct"] = 800
        style.APP["fit_selection_max_pct"] = 150
        view = _view()
        scene = view.scene()
        near = QGraphicsRectItem(0, 0, 20, 20)
        near.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsSelectable, True)
        scene.addItem(near)
        far = QGraphicsRectItem(0, 0, 20, 20)
        far.setPos(2000, 2000)
        far.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsSelectable, True)
        scene.addItem(far)
        near.setSelected(True)

        view.fit_selection()

        assert view.transform().m11() <= 1.5 + 1e-9
        expected_center = near.sceneBoundingRect().center()
        actual_center = view.mapToScene(view.viewport().rect().center())
        assert math.isclose(actual_center.x(), expected_center.x(), abs_tol=1.0)
        assert math.isclose(actual_center.y(), expected_center.y(), abs_tol=1.0)

    def test_fit_selection_caps_at_fit_selection_max_pct(
        self, offscreen_qapp, restore_style
    ):
        from PySide6.QtWidgets import QGraphicsRectItem

        style.APP["zoom_min_pct"] = 10
        style.APP["zoom_max_pct"] = 800
        style.APP["fit_selection_max_pct"] = 150
        view = _view()
        scene = view.scene()
        item = QGraphicsRectItem(0, 0, 20, 20)
        item.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsSelectable, True)
        scene.addItem(item)
        item.setSelected(True)

        received: list[float] = []
        view.zoomChanged.connect(received.append)
        view.fit_selection()

        assert view.transform().m11() <= 1.5 + 1e-9
        assert received and math.isclose(received[-1], view.zoom_percent())

    def test_fit_selection_with_nothing_selected_matches_fit_all(
        self, offscreen_qapp, restore_style
    ):
        from PySide6.QtWidgets import QGraphicsRectItem

        view = _view()
        scene = view.scene()
        scene.addItem(QGraphicsRectItem(0, 0, 100, 200))
        view.fit_selection()
        fit_selection_transform = view.transform().m11()

        view2 = _view()
        scene2 = view2.scene()
        scene2.addItem(QGraphicsRectItem(0, 0, 100, 200))
        view2.fit_all()
        fit_all_transform = view2.transform().m11()

        assert math.isclose(fit_selection_transform, fit_all_transform)


class TestSpaceKey:
    """Space-to-pan removed outright -- trackpad scroll/pinch and
    middle-drag already cover panning, and the space grab
    blocked on-canvas text editors (a note's body, a title rename)
    from ever receiving a space character."""

    def test_space_press_does_not_change_drag_mode(self, offscreen_qapp):
        view = _view()
        assert not hasattr(view, "_space_pan")
        assert view.dragMode() == QGraphicsView.DragMode.RubberBandDrag
        event = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier
        )
        view.keyPressEvent(event)
        assert view.dragMode() == QGraphicsView.DragMode.RubberBandDrag
        assert not hasattr(view, "_space_pan")

    def test_middle_button_release_restores_rubber_band(self, offscreen_qapp):
        view = _view()
        press = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            _POS,
            _POS,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.MiddleButton,
            Qt.KeyboardModifier.NoModifier,
        )
        view.mousePressEvent(press)
        assert view.dragMode() == QGraphicsView.DragMode.ScrollHandDrag
        release = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            _POS,
            _POS,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        view.mouseReleaseEvent(release)
        assert view.dragMode() == QGraphicsView.DragMode.RubberBandDrag
