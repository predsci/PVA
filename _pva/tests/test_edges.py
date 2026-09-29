"""Tests for ``views/canvas/edge_item.py``'s :func:`cubic_path`
(per-node port sides: side-aware normals replace the old
horizontal-only tangent) -- ``QtCore`` only, ungated (no
``QGraphicsItem``/``QApplication`` needed to build a ``QPainterPath``).
"""

from __future__ import annotations

import math

import pytest
from PySide6.QtCore import QPointF
from PySide6.QtGui import QPainterPath

from _pva.views.canvas.edge_item import (
    EDGE_STYLE_CHOICES,
    cubic_path,
    edge_path,
    elbow_path,
    straight_path,
)
from _pva.views.style import EDGE_STYLES, METRICS


def _control_points(path):
    """The cubic's two control points, ``elementAt(1)``/``elementAt(2)``
    (element 0 is the ``moveTo`` start, element 3 the end point)."""
    return (
        QPointF(path.elementAt(1).x, path.elementAt(1).y),
        QPointF(path.elementAt(2).x, path.elementAt(2).y),
    )


class TestCubicPathHorizontal:
    """A right-output -> left-input pair reproduces the old
    horizontal-tangent cubic exactly."""

    def test_reproduces_old_horizontal_tangent(self):
        p1 = QPointF(0.0, 40.0)
        p2 = QPointF(180.0, 40.0)
        n1 = QPointF(1.0, 0.0)  # right-output normal
        n2 = QPointF(-1.0, 0.0)  # left-input normal
        path = cubic_path(p1, n1, p2, n2)
        c1, c2 = _control_points(path)
        dx = max(
            float(EDGE_STYLES["min_tangent"]),
            abs(p2.x() - p1.x()) * float(METRICS["edge_tangent"]),
        )
        assert (c1.x(), c1.y()) == pytest.approx((p1.x() + dx, p1.y()))
        assert (c2.x(), c2.y()) == pytest.approx((p2.x() - dx, p2.y()))

    def test_start_and_end_points(self):
        p1 = QPointF(10.0, 5.0)
        p2 = QPointF(210.0, 5.0)
        path = cubic_path(p1, QPointF(1.0, 0.0), p2, QPointF(-1.0, 0.0))
        assert (path.elementAt(0).x, path.elementAt(0).y) == (p1.x(), p1.y())
        last = path.elementAt(path.elementCount() - 1)
        assert (last.x, last.y) == pytest.approx((p2.x(), p2.y()))


class TestCubicPathVertical:
    """A bottom-output -> top-input pair gives vertical control points."""

    def test_bottom_to_top_normals_give_vertical_tangents(self):
        p1 = QPointF(90.0, 60.0)
        p2 = QPointF(90.0, 260.0)
        n1 = QPointF(0.0, 1.0)  # bottom-output normal
        n2 = QPointF(0.0, -1.0)  # top-input normal
        path = cubic_path(p1, n1, p2, n2)
        c1, c2 = _control_points(path)
        dist = math.hypot(p2.x() - p1.x(), p2.y() - p1.y())
        d = max(
            float(EDGE_STYLES["min_tangent"]),
            dist * float(METRICS["edge_tangent"]),
        )
        assert (c1.x(), c1.y()) == pytest.approx((p1.x(), p1.y() + d))
        assert (c2.x(), c2.y()) == pytest.approx((p2.x(), p2.y() - d))
        # Control points share the endpoints' x -- a pure vertical S.
        assert c1.x() == pytest.approx(p1.x())
        assert c2.x() == pytest.approx(p2.x())


class TestCubicPathTangentFloor:
    def test_min_tangent_honoured_for_close_anchors(self):
        p1 = QPointF(0.0, 0.0)
        p2 = QPointF(1.0, 0.0)  # far closer than min_tangent
        path = cubic_path(p1, QPointF(1.0, 0.0), p2, QPointF(-1.0, 0.0))
        c1, _c2 = _control_points(path)
        assert c1.x() == pytest.approx(float(EDGE_STYLES["min_tangent"]))

    def test_tangent_scales_with_distance_beyond_the_floor(self):
        p1 = QPointF(0.0, 0.0)
        p2 = QPointF(1000.0, 0.0)
        path = cubic_path(p1, QPointF(1.0, 0.0), p2, QPointF(-1.0, 0.0))
        c1, _c2 = _control_points(path)
        expected = 1000.0 * float(METRICS["edge_tangent"])
        assert expected > float(EDGE_STYLES["min_tangent"])
        assert c1.x() == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Link styles (straight / angled / edge_path dispatcher)
# ---------------------------------------------------------------------------


def _start_point(path: QPainterPath) -> QPointF:
    e = path.elementAt(0)
    return QPointF(e.x, e.y)


def _end_point(path: QPainterPath) -> QPointF:
    e = path.elementAt(path.elementCount() - 1)
    return QPointF(e.x, e.y)


class TestStraightPath:
    def test_is_a_single_line(self):
        p1, p2 = QPointF(0.0, 0.0), QPointF(120.0, 40.0)
        path = straight_path(p1, p2)
        assert path.elementCount() == 2
        assert path.elementAt(0).type == QPainterPath.ElementType.MoveToElement
        assert path.elementAt(1).type == QPainterPath.ElementType.LineToElement
        assert _start_point(path) == p1
        assert _end_point(path) == p2


class TestElbowPath:
    _ELEMENT_TYPES = {
        QPainterPath.ElementType.MoveToElement,
        QPainterPath.ElementType.LineToElement,
        QPainterPath.ElementType.CurveToElement,
        QPainterPath.ElementType.CurveToDataElement,
    }

    def test_starts_and_ends_at_the_anchors(self):
        p1, p2 = QPointF(0.0, 0.0), QPointF(120.0, 60.0)
        path = elbow_path(p1, QPointF(1.0, 0.0), p2, QPointF(-1.0, 0.0))
        start, end = _start_point(path), _end_point(path)
        assert (start.x(), start.y()) == pytest.approx((p1.x(), p1.y()))
        assert (end.x(), end.y()) == pytest.approx((p2.x(), p2.y()))

    def test_contains_only_line_or_quad_elements(self):
        p1, p2 = QPointF(0.0, 0.0), QPointF(50.0, 90.0)
        path = elbow_path(p1, QPointF(0.0, 1.0), p2, QPointF(0.0, -1.0))
        for i in range(path.elementCount()):
            assert path.elementAt(i).type in self._ELEMENT_TYPES


class TestEdgePathDispatch:
    def test_dispatches_curved(self):
        p1, n1 = QPointF(0.0, 0.0), QPointF(1.0, 0.0)
        p2, n2 = QPointF(100.0, 0.0), QPointF(-1.0, 0.0)
        assert edge_path(p1, n1, p2, n2, "curved") == cubic_path(p1, n1, p2, n2)

    def test_dispatches_straight(self):
        p1, n1 = QPointF(0.0, 0.0), QPointF(1.0, 0.0)
        p2, n2 = QPointF(100.0, 0.0), QPointF(-1.0, 0.0)
        assert edge_path(p1, n1, p2, n2, "straight") == straight_path(p1, p2)

    def test_dispatches_angled(self):
        p1, n1 = QPointF(0.0, 0.0), QPointF(1.0, 0.0)
        p2, n2 = QPointF(100.0, 50.0), QPointF(-1.0, 0.0)
        assert edge_path(p1, n1, p2, n2, "angled") == elbow_path(p1, n1, p2, n2)

    def test_unknown_style_raises(self):
        p1, n1 = QPointF(0.0, 0.0), QPointF(1.0, 0.0)
        p2, n2 = QPointF(100.0, 0.0), QPointF(-1.0, 0.0)
        with pytest.raises(ValueError, match="bogus"):
            edge_path(p1, n1, p2, n2, "bogus")

    def test_choices_match_the_three_dispatched_styles(self):
        assert set(EDGE_STYLE_CHOICES) == {"curved", "angled", "straight"}
