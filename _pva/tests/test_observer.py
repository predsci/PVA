"""Tests for ``base/observer.py``: the pure LOS <-> FOV conversion
math shared by the Camera node (``base/nodes/leaves.py``) and the
Camera pane (``views/
camera.py``, ``views/camera_tab.py``). numpy only -- no Qt, pyvisual,
or pyvista import, so this module tests headless with no fixtures.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from _pva.base.observer import (
    FOCUS_MODE_LABELS,
    FOCUS_MODES,
    VIEW_MODE_ORDER,
    WHEEL_MODES,
    check_pose,
    fov_to_los,
    los_aspect,
    los_to_rmin,
    los_view_angle,
    read_los_view,
    read_orientation,
    rmin_to_view_angle,
    scale_los_to_view_angle,
    set_orientation,
    view_angle_to_rmin,
)


class TestFocusModes:
    def test_modes_and_labels_agree(self):
        assert FOCUS_MODES == ("explicit", "los", "fov")
        assert set(FOCUS_MODE_LABELS) == set(FOCUS_MODES)
        for mode in FOCUS_MODES:
            assert isinstance(FOCUS_MODE_LABELS[mode], str)
            assert FOCUS_MODE_LABELS[mode] != ""

    def test_labels_are_the_view_dropdown_text(self):
        assert FOCUS_MODE_LABELS == {
            "fov": "Field of View",
            "los": "Line of Sight",
            "explicit": "Explicit Focus",
        }

    def test_view_mode_order_is_a_permutation_of_focus_modes(self):
        assert VIEW_MODE_ORDER == ("fov", "los", "explicit")
        assert sorted(VIEW_MODE_ORDER) == sorted(FOCUS_MODES)


class TestFovToLos:
    def test_symmetric_square_values(self):
        # rmin = d_obs * sin(a) => a = asin(rmin / d_obs).
        x0, x1, y0, y1 = fov_to_los(5.0, 10.0)
        expected = math.degrees(math.asin(5.0 / 10.0))
        assert x0 == pytest.approx(-expected)
        assert x1 == pytest.approx(expected)
        assert y0 == pytest.approx(-expected)
        assert y1 == pytest.approx(expected)

    def test_small_rmin_gives_a_small_angle(self):
        x0, x1, y0, y1 = fov_to_los(1.0, 100.0)
        assert x1 == pytest.approx(-x0)
        assert y1 == pytest.approx(-y0)
        assert 0.0 < x1 < 1.0

    def test_rmin_at_or_beyond_observer_distance_raises(self):
        with pytest.raises(ValueError, match="observer distance"):
            fov_to_los(10.0, 10.0)
        with pytest.raises(ValueError, match="observer distance"):
            fov_to_los(20.0, 10.0)

    def test_negative_rmin_raises(self):
        with pytest.raises(ValueError, match="observer distance"):
            fov_to_los(-1.0, 10.0)


class TestLosToRmin:
    def test_inverts_fov_to_los(self):
        d_obs = 12.5
        for rmin in (0.0, 1.0, 4.0, 9.9):
            los = fov_to_los(rmin, d_obs)
            assert los_to_rmin(los, d_obs) == pytest.approx(rmin)

    def test_zero_extent_gives_zero_rmin(self):
        assert los_to_rmin((-1.0, -1.0, 2.0, 2.0), 10.0) == pytest.approx(0.0)


class TestLosViewAngle:
    def test_is_the_absolute_vertical_extent(self):
        assert los_view_angle((-2.0, 2.0, -3.0, 5.0)) == pytest.approx(8.0)
        assert los_view_angle((-1.0, 1.0, 5.0, -3.0)) == pytest.approx(8.0)

    def test_zero_extent(self):
        assert los_view_angle((-1.0, 1.0, 4.0, 4.0)) == pytest.approx(0.0)


class TestCheckPose:
    """Degenerate-pose guard shared by ``CameraObserver.apply_pose``/
    ``apply_state`` (both Cartesian-frame only)."""

    def test_valid_pose_passes(self):
        assert check_pose((10.0, math.pi / 2, 0.0), (0.0, 0.0, 0.0)) is None

    def test_theta_zero_raises_polar_axis(self):
        with pytest.raises(ValueError, match="polar axis"):
            check_pose((10.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    def test_theta_pi_raises_polar_axis(self):
        with pytest.raises(ValueError, match="polar axis"):
            check_pose((10.0, math.pi, 0.0), (0.0, 0.0, 0.0))

    def test_theta_near_but_off_axis_passes(self):
        assert check_pose((10.0, 1e-3, 0.0), (0.0, 0.0, 0.0)) is None

    def test_focus_equal_to_position_raises_coincides(self):
        with pytest.raises(ValueError, match="coincides"):
            check_pose((10.0, math.pi / 2, 0.0), (10.0, math.pi / 2, 0.0))

    def test_coincidence_check_is_cartesian_not_per_component(self):
        # Both at the origin in Cartesian (r=0) despite differing
        # theta/phi -- the comparison must catch this.
        with pytest.raises(ValueError, match="coincides"):
            check_pose((0.0, 1.0, 2.0), (0.0, 0.3, 1.2))

    def test_focus_matters_false_skips_coincidence_but_not_polar_axis(self):
        assert (
            check_pose(
                (10.0, math.pi / 2, 0.0), (10.0, math.pi / 2, 0.0), focus_matters=False
            )
            is None
        )
        with pytest.raises(ValueError, match="polar axis"):
            check_pose((10.0, 0.0, 0.0), (0.0, 0.0, 0.0), focus_matters=False)


class TestLosAspect:
    """The horizontal:vertical aspect a letterboxed viewport must
    honor so an applied LOS view renders at its typed extent."""

    def test_four_by_three(self):
        assert los_aspect((-4.0, 4.0, -3.0, 3.0)) == pytest.approx(4.0 / 3.0)

    def test_symmetric_fov_is_square(self):
        los = fov_to_los(5.0, 10.0)
        assert los_aspect(los) == pytest.approx(1.0)

    def test_zero_height_is_none(self):
        assert los_aspect((-1.0, 1.0, 4.0, 4.0)) is None


class _StubCamera:
    """A minimal ``camera.roll`` target for
    :func:`~_pva.base.observer.set_orientation`'s fallback path."""

    def __init__(self) -> None:
        self.roll = 0.0


class _Orientation:
    """A settable stand-in for pyvisual's ``ObserverOrientation`` --
    the ``observer_orientation`` getter's return value (mirrors
    ``pyvisual.core.mixins``' own named tuple's single ``p_angle``
    field)."""

    def __init__(self, p_angle: float) -> None:
        self.p_angle = p_angle


class _StubPlotter:
    """A duck-typed plotter surface for :func:`~_pva.base.observer.
    set_orientation`/:func:`~_pva.base.observer.read_orientation`/
    :func:`~_pva.base.observer.read_los_view`: a settable
    ``observer_orientation`` (recording every assignment) and a plain
    ``observer_los_view``."""

    def __init__(
        self,
        p_angle: float = 0.0,
        los_view: tuple[float, float, float, float] = (-1.0, 1.0, -1.0, 1.0),
    ) -> None:
        self.camera = _StubCamera()
        self._p_angle = p_angle
        self._los_view = los_view
        self.observer_orientation_calls: list[float] = []

    @property
    def observer_orientation(self):
        return _Orientation(self._p_angle)

    @observer_orientation.setter
    def observer_orientation(self, p_angle):
        self._p_angle = p_angle
        self.observer_orientation_calls.append(p_angle)

    @property
    def observer_los_view(self):
        return self._los_view


class _WarningOrientationPlotter:
    """A plotter whose ``observer_orientation``/``observer_los_view``
    getters reproduce pyvisual's own ``RuntimeWarning``-then-``NaN``
    behavior for a degenerate pose (``0.0 / 0.0``) -- proves
    :func:`~_pva.base.observer.read_orientation`/:func:`~_pva.base.
    observer.read_los_view` swallow it rather than letting it escape."""

    def __init__(self) -> None:
        self.camera = _StubCamera()

    @property
    def observer_orientation(self):
        zero = np.float64(0.0)
        return _Orientation(zero / zero)

    @property
    def observer_los_view(self):
        zero = np.float64(0.0)
        bad = zero / zero
        return (bad, bad, bad, bad)


class TestOrientationGuards:
    """:func:`~_pva.base.observer.set_orientation`/:func:`~_pva.base.
    observer.read_orientation`/:func:`~_pva.base.observer.
    read_los_view` -- the app-side wrapping of pyvisual's own
    derived-roll surface that keeps a degenerate pose from ever
    reaching ``camera.roll``/``camera.up`` as ``NaN``, and keeps its
    ``RuntimeWarning`` out of the console."""

    def test_set_orientation_with_finite_current_uses_the_setter(self):
        stub = _StubPlotter(p_angle=10.0)
        set_orientation(stub, 45.0)
        assert stub.observer_orientation_calls == [45.0]
        assert stub.camera.roll == 0.0

    def test_set_orientation_with_nan_current_adjusts_camera_roll(self):
        stub = _StubPlotter(p_angle=math.nan)
        stub.camera.roll = 5.0
        set_orientation(stub, 20.0)
        assert stub.observer_orientation_calls == []
        assert stub.camera.roll == pytest.approx(25.0)

    def test_read_orientation_returns_the_finite_value_unchanged(self):
        stub = _StubPlotter(p_angle=12.5)
        assert read_orientation(stub) == 12.5

    def test_read_los_view_returns_the_finite_value_unchanged(self):
        stub = _StubPlotter(los_view=(-3.0, 3.0, -2.0, 2.0))
        assert read_los_view(stub) == (-3.0, 3.0, -2.0, 2.0)

    def test_read_orientation_swallows_the_warning_and_returns_nan(self):
        stub = _WarningOrientationPlotter()
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = read_orientation(stub)
        assert math.isnan(result)

    def test_read_los_view_swallows_the_warning_and_returns_nan(self):
        stub = _WarningOrientationPlotter()
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = read_los_view(stub)
        assert all(math.isnan(c) for c in result)


class TestViewAngleRmin:
    def test_view_angle_to_rmin_matches_los_to_rmin_on_a_square_los(self):
        assert view_angle_to_rmin(4.0, 10.0) == pytest.approx(
            los_to_rmin((-2.0, 2.0, -2.0, 2.0), 10.0)
        )

    def test_rmin_to_view_angle_is_two_asin(self):
        assert rmin_to_view_angle(2.0, 10.0) == pytest.approx(2 * math.degrees(math.asin(0.2)))

    def test_round_trip(self):
        assert rmin_to_view_angle(view_angle_to_rmin(37.5, 10.0), 10.0) == pytest.approx(37.5)

    def test_rmin_at_or_beyond_d_obs_raises(self):
        with pytest.raises(ValueError, match="observer distance"):
            rmin_to_view_angle(10.0, 10.0)


class TestScaleLosToViewAngle:
    def test_rescales_symmetrically_keeping_aspect(self):
        assert scale_los_to_view_angle((-2.0, 2.0, -1.0, 1.0), 4.0) == pytest.approx(
            (-4.0, 4.0, -2.0, 2.0)
        )

    def test_off_center_view_keeps_its_center(self):
        assert scale_los_to_view_angle((1.0, 3.0, 4.0, 6.0), 1.0) == pytest.approx(
            (1.5, 2.5, 4.5, 5.5)
        )

    def test_degenerate_height_uses_aspect_one(self):
        assert scale_los_to_view_angle((0.0, 0.0, 1.0, 1.0), 2.0) == pytest.approx(
            (-1.0, 1.0, 0.0, 2.0)
        )

    def test_inverted_extents_keep_their_sign(self):
        assert scale_los_to_view_angle((2.0, -2.0, 1.0, -1.0), 4.0) == pytest.approx(
            (4.0, -4.0, 2.0, -2.0)
        )

    def test_wheel_modes(self):
        assert WHEEL_MODES == ("dolly", "view_angle")
