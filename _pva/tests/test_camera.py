"""Tests for ``views/camera.py``'s :class:`CameraObserver` /
:class:`ObserverState` (the Camera-pane focus-mode consolidation): a
plain-Python get/set/follow/solar-north wrapper over pyvisual's
``ObserverMixin``, modeled on
``views/viewport.py``'s ``_PickArming`` -- headless, no ``QApplication``
needed, driven against a recording stub plotter (mirrors
``test_viewport.py``'s ``_StubPlotter``, extended with settable
``observer_*`` properties and the solar-north surface).
"""

from __future__ import annotations

import math
from collections import namedtuple

import pytest

from _pva.base.observer import los_to_rmin
from _pva.views.camera import CameraObserver, ObserverState

_Orientation = namedtuple("_Orientation", ["p_angle"])


class _StubIren:
    """A recording stand-in for the plotter's VTK interactor."""

    def __init__(self) -> None:
        self.added: list[tuple[str, object, int]] = []
        self.removed: list[int] = []
        self._next_id = 1

    def add_observer(self, name, callback):
        observer_id = self._next_id
        self._next_id += 1
        self.added.append((name, callback, observer_id))
        return observer_id

    def remove_observer(self, observer_id):
        self.removed.append(observer_id)


class _StubPlotter:
    """A recording stand-in for the ``ObserverMixin`` surface
    :class:`~_pva.views.camera.CameraObserver` touches: settable
    ``observer_*`` properties (recording assignment order in
    ``calls``), ``iren.add_observer``/``remove_observer``,
    ``add``/``remove_fixed_solar_north_observer``, and
    ``enable_trackball_style``."""

    def __init__(self) -> None:
        self.iren = _StubIren()
        self.camera = _StubCamera()
        self._position = (1.0, 2.0, 3.0)
        self._focus = (4.0, 5.0, 6.0)
        self._viewup = (7.0, 8.0, 9.0)
        self._p_angle = 10.0
        self._los_view = (1.0, 2.0, 3.0, 4.0)
        self.calls: list[str] = []
        self.render_calls = 0
        self.fixed_solar_north_added = 0
        self.fixed_solar_north_removed = 0
        self.fixed_solar_north_args: list[float] = []
        self.trackball_style_calls = 0

    @property
    def observer_position(self):
        return self._position

    @observer_position.setter
    def observer_position(self, value):
        self._position = value
        self.calls.append("position")

    @property
    def observer_focus(self):
        return self._focus

    @observer_focus.setter
    def observer_focus(self, value):
        self._focus = value
        self.calls.append("focus")

    @property
    def observer_viewup(self):
        return self._viewup

    @observer_viewup.setter
    def observer_viewup(self, value):
        self._viewup = value
        self.calls.append("viewup")

    @property
    def observer_orientation(self):
        return _Orientation(self._p_angle)

    @observer_orientation.setter
    def observer_orientation(self, p_angle):
        self._p_angle = p_angle
        self.calls.append("orientation")

    @property
    def observer_los_view(self):
        return self._los_view

    @observer_los_view.setter
    def observer_los_view(self, value):
        self._los_view = value
        self.calls.append("los_view")

    @property
    def observer_fov_view(self):
        return None

    @observer_fov_view.setter
    def observer_fov_view(self, rmin):
        dobs = self._position[0]
        if rmin >= dobs:
            raise ValueError(f"rmin {rmin} >= observer distance {dobs}")
        self._los_view = (-rmin, rmin, -rmin, rmin)
        self.calls.append("fov_view")

    def render(self):
        self.render_calls += 1
        self.calls.append("render")

    def reset_camera(self):
        self.calls.append("reset_camera")

    def add_fixed_solar_north_observer(self, p_angle=0):
        self.fixed_solar_north_added += 1
        self.fixed_solar_north_args.append(p_angle)

    def remove_fixed_solar_north_observer(self):
        self.fixed_solar_north_removed += 1

    def enable_trackball_style(self):
        self.trackball_style_calls += 1


class _StubCamera:
    """A recording stand-in for ``pyvista.Camera``'s raw ``position``/
    ``focal_point``/``up`` -- the surface :class:`CameraObserver` reads
    and writes directly on a ``"spherical"`` viewport, bypassing
    ``observer_position``/``observer_focus``/``observer_viewup``
    entirely."""

    def __init__(self) -> None:
        self.position = (11.0, 12.0, 13.0)
        self.focal_point = (14.0, 15.0, 16.0)
        self.up = (17.0, 18.0, 19.0)
        #: :func:`~_pva.base.observer.set_orientation`'s fallback target
        #: when the stub's ``p_angle`` reads as non-finite.
        self.roll = 0.0


class _NoMethodsStub:
    """A plotter exposing nothing at all -- every
    :class:`CameraObserver` call must degrade to ``False``."""


class _NoResetPlotter(_StubPlotter):
    """A plotter with the full ``observer_*`` surface but no
    ``reset_camera`` -- :meth:`CameraObserver.reset` must degrade that
    one call gracefully while still returning :meth:`read`."""

    reset_camera = None


class TestRead:
    def test_returns_observer_state_from_the_five_properties(self):
        stub = _StubPlotter()
        state = CameraObserver(stub).read()
        assert state == ObserverState(
            position=(1.0, 2.0, 3.0),
            focus=(4.0, 5.0, 6.0),
            viewup=(7.0, 8.0, 9.0),
            p_angle=10.0,
            los_view=(1.0, 2.0, 3.0, 4.0),
            fov_rmin=los_to_rmin((1.0, 2.0, 3.0, 4.0), 1.0),
        )

    def test_fov_rmin_is_derived_via_los_to_rmin(self):
        stub = _StubPlotter()
        stub._position = (10.0, 0.0, 0.0)
        stub._los_view = (-4.0, 4.0, -4.0, 4.0)
        state = CameraObserver(stub).read()
        assert state.fov_rmin == pytest.approx(los_to_rmin((-4.0, 4.0, -4.0, 4.0), 10.0))

    def test_none_with_no_plotter(self):
        assert CameraObserver().read() is None

    def test_raises_when_p_angle_is_nan(self):
        stub = _StubPlotter()
        stub._p_angle = math.nan
        with pytest.raises(ValueError, match="degenerate"):
            CameraObserver(stub).read()

    def test_raises_when_los_view_has_a_nan_component(self):
        stub = _StubPlotter()
        stub._los_view = (1.0, math.nan, 3.0, 4.0)
        with pytest.raises(ValueError, match="degenerate"):
            CameraObserver(stub).read()


class TestApplyPose:
    def test_sets_position_viewup_focus_orientation_in_order_and_renders_once(
        self,
    ):
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        state = ObserverState(
            position=(11.0, 0.5, 0.0),
            focus=(0.0, 0.0, 0.0),
            viewup=(0.0, 0.0, 1.0),
            p_angle=45.0,
            los_view=(-1.0, 1.0, -1.0, 1.0),
            fov_rmin=2.0,
        )
        observer.apply_pose(state)
        assert stub.calls == ["position", "viewup", "focus", "orientation", "render"]
        assert stub.render_calls == 1
        assert stub.observer_position == (11.0, 0.5, 0.0)
        assert stub.observer_focus == (0.0, 0.0, 0.0)
        assert stub.observer_viewup == (0.0, 0.0, 1.0)
        assert stub.observer_orientation.p_angle == 45.0

    def test_no_plotter_returns_false(self):
        state = ObserverState(
            (1, 0, 0), (0, 0, 0), (0, 0, 1), 0.0, (-1, 1, -1, 1), 2.0
        )
        assert CameraObserver().apply_pose(state) is False

    def test_theta_zero_raises_and_makes_no_calls(self):
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        state = ObserverState(
            position=(10.0, 0.0, 0.0),
            focus=(0.0, 0.0, 0.0),
            viewup=(0.0, 0.0, 1.0),
            p_angle=0.0,
            los_view=(-1.0, 1.0, -1.0, 1.0),
            fov_rmin=2.0,
        )
        with pytest.raises(ValueError, match="polar axis"):
            observer.apply_pose(state)
        assert stub.calls == []
        assert stub.render_calls == 0


class TestApplyLosViewAndFov:
    def test_apply_los_view_forwards(self):
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        observer.apply_los_view(-2.0, 2.0, -3.0, 3.0)
        assert stub.observer_los_view == (-2.0, 2.0, -3.0, 3.0)
        assert "los_view" in stub.calls

    def test_apply_fov_forwards(self):
        stub = _StubPlotter()
        stub._position = (10.0, 0.0, 0.0)
        observer = CameraObserver(stub)
        observer.apply_fov(4.0)
        assert "fov_view" in stub.calls

    def test_apply_fov_propagates_value_error(self):
        stub = _StubPlotter()
        stub._position = (10.0, 0.0, 0.0)
        observer = CameraObserver(stub)
        with pytest.raises(ValueError):
            observer.apply_fov(20.0)


class TestApplyState:
    """The Camera pane's single Set: pose + the chosen focus source +
    p-angle + solar north, in one call."""

    @staticmethod
    def _state(**overrides):
        fields = {
            "position": (11.0, 0.5, 0.0),
            "focus": (0.0, 0.0, 0.0),
            "viewup": (0.0, 0.0, 1.0),
            "p_angle": 45.0,
            "los_view": (-1.0, 1.0, -1.0, 1.0),
            "fov_rmin": 2.0,
        }
        fields.update(overrides)
        return ObserverState(**fields)

    def test_explicit_mode_call_order(self):
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        observer.apply_state(self._state(), focus_mode="explicit", solar_north=False)
        assert stub.calls == ["position", "viewup", "focus", "orientation", "render"]
        assert stub.observer_focus == (0.0, 0.0, 0.0)
        assert stub.fixed_solar_north_added == 0
        assert stub.trackball_style_calls == 1  # set_solar_north(False), always called

    def test_los_mode_call_order_and_value(self):
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        observer.apply_state(
            self._state(los_view=(-2.0, 2.0, -3.0, 3.0)),
            focus_mode="los",
            solar_north=False,
        )
        # The (orientation, los_view) pair runs twice -- a convergence
        # pass for the roll, mirroring the node path's
        # ``_PickArming.apply_camera``.
        assert stub.calls == [
            "position",
            "viewup",
            "orientation",
            "los_view",
            "orientation",
            "los_view",
            "render",
        ]
        assert stub.observer_los_view == (-2.0, 2.0, -3.0, 3.0)

    def test_los_mode_uses_camera_roll_when_the_stubs_p_angle_is_nan(self):
        # set_orientation's fallback: with the plotter's own current
        # roll unreadable (NaN), the adjustment goes straight onto
        # camera.roll instead of through observer_orientation.
        stub = _StubPlotter()
        stub._p_angle = math.nan
        observer = CameraObserver(stub)
        observer.apply_state(
            self._state(los_view=(-2.0, 2.0, -3.0, 3.0)),
            focus_mode="los",
            solar_north=False,
        )
        assert stub.calls == ["position", "viewup", "los_view", "los_view", "render"]
        assert stub.camera.roll == pytest.approx(2 * self._state().p_angle)
        assert stub.observer_los_view == (-2.0, 2.0, -3.0, 3.0)

    def test_fov_mode_computes_the_los_view_and_applies_it(self):
        from _pva.base.observer import fov_to_los

        stub = _StubPlotter()
        stub._position = (10.0, 0.5, 0.0)
        observer = CameraObserver(stub)
        observer.apply_state(
            self._state(position=(10.0, 0.5, 0.0), fov_rmin=4.0),
            focus_mode="fov",
            solar_north=False,
        )
        assert stub.calls == [
            "position",
            "viewup",
            "orientation",
            "los_view",
            "orientation",
            "los_view",
            "render",
        ]
        assert stub.observer_los_view == pytest.approx(fov_to_los(4.0, 10.0))

    def test_fov_mode_propagates_value_error(self):
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        with pytest.raises(ValueError, match="observer distance"):
            observer.apply_state(
                self._state(position=(10.0, 0.5, 0.0), fov_rmin=20.0),
                focus_mode="fov",
                solar_north=False,
            )

    def test_solar_north_forwarded(self):
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        observer.apply_state(self._state(), focus_mode="explicit", solar_north=True)
        assert stub.fixed_solar_north_added == 1
        assert stub.fixed_solar_north_args == [0.0]

    def test_no_plotter_returns_false(self):
        observer = CameraObserver()
        assert (
            observer.apply_state(self._state(), focus_mode="explicit", solar_north=False)
            is False
        )

    def test_explicit_mode_focus_equals_position_raises_and_makes_no_calls(self):
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        with pytest.raises(ValueError, match="coincides"):
            observer.apply_state(
                self._state(focus=(11.0, 0.5, 0.0)),
                focus_mode="explicit",
                solar_north=False,
            )
        assert stub.calls == []
        assert stub.render_calls == 0

    def test_los_mode_theta_zero_raises(self):
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        with pytest.raises(ValueError, match="polar axis"):
            observer.apply_state(
                self._state(position=(11.0, 0.0, 0.0)),
                focus_mode="los",
                solar_north=False,
            )

    def test_los_mode_focus_equal_to_position_does_not_raise(self):
        # focus is irrelevant in los/fov modes -- the LOS setter
        # overwrites it, so only the polar-axis check applies.
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        observer.apply_state(
            self._state(focus=(11.0, 0.5, 0.0)),
            focus_mode="los",
            solar_north=False,
        )
        assert stub.observer_los_view == pytest.approx((-1.0, 1.0, -1.0, 1.0))


class TestSphericalFrame:
    """On a ``"spherical"`` viewport (``set_plotter(..., frame=
    "spherical")``), :meth:`read`/:meth:`apply_pose`/:meth:`apply_state`
    read and write ``camera.position``/``.focal_point``/``.up``
    directly -- bypassing ``observer_position``/``observer_focus``/
    ``observer_viewup`` entirely (those always round-trip through
    ``spherical_to_cartesian``, meaningless for a raw viewport)."""

    def test_read_uses_the_raw_camera_triple(self):
        stub = _StubPlotter()
        observer = CameraObserver()
        observer.set_plotter(stub, frame="spherical")
        state = observer.read()
        assert state.position == (11.0, 12.0, 13.0)
        assert state.focus == (14.0, 15.0, 16.0)
        assert state.viewup == (17.0, 18.0, 19.0)
        # observer_position/_focus/_viewup were never touched.
        assert stub.calls == []

    def test_apply_pose_writes_the_raw_camera_triple(self):
        stub = _StubPlotter()
        observer = CameraObserver()
        observer.set_plotter(stub, frame="spherical")
        state = ObserverState(
            position=(1.0, 2.0, 3.0),
            focus=(4.0, 5.0, 6.0),
            viewup=(0.0, 0.0, 1.0),
            p_angle=0.0,
            los_view=(-1.0, 1.0, -1.0, 1.0),
            fov_rmin=2.0,
        )
        observer.apply_pose(state)
        assert stub.camera.position == (1.0, 2.0, 3.0)
        assert stub.camera.focal_point == (4.0, 5.0, 6.0)
        assert stub.camera.up == (0.0, 0.0, 1.0)
        # p_angle is skipped in the spherical branch too
        # (observer_orientation untouched) -- consistent with
        # apply_state's own spherical branch.
        assert stub.calls == ["render"]

    def test_apply_state_ignores_focus_mode_and_solar_north(self):
        stub = _StubPlotter()
        observer = CameraObserver()
        observer.set_plotter(stub, frame="spherical")
        state = ObserverState(
            position=(1.0, 2.0, 3.0),
            focus=(4.0, 5.0, 6.0),
            viewup=(0.0, 0.0, 1.0),
            p_angle=0.0,
            los_view=(-1.0, 1.0, -1.0, 1.0),
            fov_rmin=2.0,
        )
        # "los" would normally need real solar-frame LOS math -- on a
        # spherical viewport it is silently ignored (no exception), and
        # solar_north=True never reaches add_fixed_solar_north_observer.
        observer.apply_state(state, focus_mode="los", solar_north=True)
        assert stub.camera.position == (1.0, 2.0, 3.0)
        assert stub.camera.focal_point == (4.0, 5.0, 6.0)
        assert stub.fixed_solar_north_added == 0
        assert stub.trackball_style_calls == 0
        assert stub.calls == ["render"]  # no observer_* property touched

    def test_apply_state_with_focus_equal_to_position_applies_untouched(self):
        # check_pose never runs on a "spherical" viewport -- the raw
        # branch mirrors every other spherical-frame no-op.
        stub = _StubPlotter()
        observer = CameraObserver()
        observer.set_plotter(stub, frame="spherical")
        state = ObserverState(
            position=(1.0, 2.0, 3.0),
            focus=(1.0, 2.0, 3.0),
            viewup=(0.0, 0.0, 1.0),
            p_angle=0.0,
            los_view=(-1.0, 1.0, -1.0, 1.0),
            fov_rmin=2.0,
        )
        observer.apply_state(state, focus_mode="explicit", solar_north=False)
        assert stub.camera.position == (1.0, 2.0, 3.0)
        assert stub.camera.focal_point == (1.0, 2.0, 3.0)

    def test_default_frame_is_still_cartesian(self):
        """Regression guard: omitting ``frame=`` on ``set_plotter``
        keeps the historical ``observer_*`` round trip."""
        stub = _StubPlotter()
        observer = CameraObserver()
        observer.set_plotter(stub)
        state = observer.read()
        assert state.position == (1.0, 2.0, 3.0)  # observer_position, not camera.position


class TestReset:
    """:meth:`CameraObserver.reset` replaces the VTK ``r`` key OnChar
    binding swallowed by ``suppress_char_events`` --
    ``reset_camera`` via :meth:`~CameraObserver._safe_call`, then
    :meth:`~CameraObserver.read`."""

    def test_no_plotter_returns_none_and_makes_no_calls(self):
        observer = CameraObserver()
        assert observer.reset() is None

    def test_calls_reset_camera_and_returns_read(self):
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        state = observer.reset()
        assert stub.calls == ["reset_camera"]
        assert state == observer.read()

    def test_stub_missing_reset_camera_still_returns_read(self):
        stub = _NoResetPlotter()
        observer = CameraObserver(stub)
        state = observer.reset()
        assert state == observer.read()

    def test_never_invokes_the_letterbox_callback(self):
        stub = _StubPlotter()
        calls: list[float | None] = []
        observer = CameraObserver()
        observer.set_plotter(stub, letterbox=calls.append)
        observer.reset()
        assert calls == []

    def test_calls_reset_camera_then_propagates_reads_value_error(self):
        stub = _StubPlotter()
        stub._p_angle = math.nan
        observer = CameraObserver(stub)
        with pytest.raises(ValueError, match="degenerate"):
            observer.reset()
        assert stub.calls == ["reset_camera"]


class TestLetterbox:
    """``set_plotter``'s ``letterbox=`` callback is injected by the
    Camera tab
    (``views/camera_tab.py``'s ``_bind_current_plotter``) and fired by
    :meth:`CameraObserver.apply_state` -- ``None`` for ``"explicit"``,
    the LOS view's :func:`~_pva.base.observer.los_aspect` for
    ``"los"``/``"fov"`` (always 1.0 for ``"fov"``)."""

    @staticmethod
    def _state(**overrides):
        fields = {
            "position": (11.0, 0.5, 0.0),
            "focus": (0.0, 0.0, 0.0),
            "viewup": (0.0, 0.0, 1.0),
            "p_angle": 45.0,
            "los_view": (-1.0, 1.0, -1.0, 1.0),
            "fov_rmin": 2.0,
        }
        fields.update(overrides)
        return ObserverState(**fields)

    def test_los_mode_calls_the_recorder_with_los_aspect(self):
        from _pva.base.observer import los_aspect

        stub = _StubPlotter()
        calls: list[float | None] = []
        observer = CameraObserver()
        observer.set_plotter(stub, letterbox=calls.append)
        los = (-2.0, 2.0, -3.0, 3.0)
        observer.apply_state(
            self._state(los_view=los), focus_mode="los", solar_north=False
        )
        assert calls == [los_aspect(los)]

    def test_fov_mode_calls_the_recorder_with_one(self):
        stub = _StubPlotter()
        stub._position = (10.0, 0.5, 0.0)
        calls: list[float | None] = []
        observer = CameraObserver()
        observer.set_plotter(stub, letterbox=calls.append)
        observer.apply_state(
            self._state(position=(10.0, 0.5, 0.0), fov_rmin=4.0),
            focus_mode="fov",
            solar_north=False,
        )
        assert calls == pytest.approx([1.0])

    def test_explicit_mode_calls_the_recorder_with_none(self):
        stub = _StubPlotter()
        calls: list[float | None] = []
        observer = CameraObserver()
        observer.set_plotter(stub, letterbox=calls.append)
        observer.apply_state(self._state(), focus_mode="explicit", solar_north=False)
        assert calls == [None]

    def test_apply_pose_never_calls_the_recorder(self):
        stub = _StubPlotter()
        calls: list[float | None] = []
        observer = CameraObserver()
        observer.set_plotter(stub, letterbox=calls.append)
        observer.apply_pose(self._state())
        assert calls == []

    def test_rebinding_the_plotter_drops_the_old_callback(self):
        old = _StubPlotter()
        new = _StubPlotter()
        old_calls: list[float | None] = []
        observer = CameraObserver()
        observer.set_plotter(old, letterbox=old_calls.append)
        observer.set_plotter(new)  # no letterbox this time
        observer.apply_state(self._state(), focus_mode="explicit", solar_north=False)
        assert old_calls == []

    def test_none_callback_is_safe(self):
        stub = _StubPlotter()
        observer = CameraObserver()
        observer.set_plotter(stub)  # no letterbox= kwarg
        assert (
            observer.apply_state(self._state(), focus_mode="los", solar_north=False)
            is True
        )


class TestFollow:
    def test_set_follow_true_adds_exactly_one_observer(self):
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        observer.set_follow(True, lambda *_args: None)
        assert len(stub.iren.added) == 1
        name, _callback, _observer_id = stub.iren.added[0]
        assert name == "EndInteractionEvent"

    def test_firing_the_observer_calls_back_with_a_fresh_read(self):
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        seen: list[ObserverState] = []
        observer.set_follow(True, seen.append)
        _name, callback, _observer_id = stub.iren.added[0]

        stub._position = (99.0, 0.0, 0.0)
        callback()
        assert len(seen) == 1
        assert seen[0].position == (99.0, 0.0, 0.0)

    def test_set_follow_false_removes_it(self):
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        observer.set_follow(True, lambda *_args: None)
        observer_id = stub.iren.added[0][2]
        observer.set_follow(False)
        assert stub.iren.removed == [observer_id]

    def test_set_plotter_moves_the_observer_to_the_new_plotter(self):
        old = _StubPlotter()
        new = _StubPlotter()
        observer = CameraObserver(old)
        observer.set_follow(True, lambda *_args: None)
        old_observer_id = old.iren.added[0][2]

        observer.set_plotter(new)
        assert old.iren.removed == [old_observer_id]
        assert len(new.iren.added) == 1
        assert new.iren.added[0][0] == "EndInteractionEvent"

    def test_firing_the_observer_skips_the_callback_when_read_raises(self):
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        seen: list[ObserverState] = []
        observer.set_follow(True, seen.append)
        _name, callback, _observer_id = stub.iren.added[0]

        stub._p_angle = math.nan
        callback()  # must not raise, and must not call back
        assert seen == []


class TestSolarNorth:
    def test_set_solar_north_true_calls_add_fixed_solar_north_observer(self):
        stub = _StubPlotter()
        CameraObserver(stub).set_solar_north(True)
        assert stub.fixed_solar_north_added == 1
        assert stub.fixed_solar_north_args == [0.0]

    def test_set_solar_north_false_calls_enable_trackball_style(self):
        stub = _StubPlotter()
        observer = CameraObserver(stub)
        observer.set_solar_north(False)
        assert stub.trackball_style_calls == 1
        assert stub.fixed_solar_north_removed == 0

    def test_set_plotter_with_solar_north_on_trackballs_the_old_plotter_only(self):
        old = _StubPlotter()
        new = _StubPlotter()
        observer = CameraObserver(old)
        observer.set_solar_north(True)

        observer.set_plotter(new)

        assert old.trackball_style_calls == 1
        assert new.trackball_style_calls == 0

    def test_observer_has_no_solar_north_up_attribute(self):
        assert not hasattr(CameraObserver(), "solar_north_up")


class TestOverlayRemoved:
    """The camera-state text overlay is gone outright -- the Camera
    node never had one."""

    def test_no_overlay_methods_remain(self):
        observer = CameraObserver()
        assert not hasattr(observer, "set_overlay")
        assert not hasattr(observer, "_detach_overlay")


class TestMissingMethodsDegradeGracefully:
    def test_calls_return_false_without_raising(self):
        observer = CameraObserver(_NoMethodsStub())
        assert observer.set_solar_north(True) is False
        assert observer.set_solar_north(False) is False
        assert observer.set_follow(True, lambda *_args: None) is False
