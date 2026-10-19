"""The Camera tab's plain-Python core: :class:`CameraObserver` wraps
pyvisual's ``ObserverMixin`` (already mixed into
:class:`~_pva.views.viewport.QtPlot3d` but, before this module, never
used by the app) behind a Qt-free surface :class:`~_pva.views.
camera_tab.CameraTab` drives.

Modeled on :class:`~_pva.views.viewport._PickArming`: constructible
and testable without a ``QApplication`` or a live VTK widget against a
recording stub plotter, exactly like that class's own tests
(``tests/test_viewport.py::_StubPlotter``).

The solar-north (:meth:`set_solar_north`) and follow
(:meth:`set_follow`) methods are wrapped so a plotter lacking the
underlying mixin method (a stub missing one, or a headless/undocked
Camera tab with no resolvable viewport) degrades to a no-op returning
``False``, never a crash in the GUI.  :meth:`read`, :meth:`apply_pose`,
:meth:`apply_los_view`, :meth:`apply_fov`, and :meth:`apply_state` touch
``observer_*`` directly and are **not** guarded this way -- a plotter
missing one of those properties raises ``AttributeError`` same as any
other broken duck type, and a requested FOV rmin not smaller than the
observer distance always raises ``ValueError`` (from
:meth:`apply_fov`, which forwards to pyvisual's own
``observer_fov_view``, or from :meth:`apply_state`'s own
:func:`~_pva.base.observer.fov_to_los` call in ``fov`` focus mode) so
the Camera tab can show it inline.

A degenerate pose -- ``focus`` coinciding with ``position``, or
``position`` on the solar polar axis, either of which leaves the
camera roll (and derived p-angle) undefined -- is refused before it
can reach the plotter: :func:`~_pva.base.observer.check_pose` guards
:meth:`apply_pose`/:meth:`apply_state` (Cartesian frame only), and
:meth:`read` itself raises ``ValueError`` when the plotter already
carries a non-finite pose (a stale ``NaN`` already in ``camera.up``,
or a degenerate derived roll). Both surface as the same
``ValueError`` the Camera tab shows on its inline ``apply_error``
label rather than clamping spin boxes to a ``NaN``-derived range
maximum. Every write/read of pyvisual's own derived roll goes through
:func:`~_pva.base.observer.set_orientation`/:func:`~_pva.base.
observer.read_orientation` (and ``observer_los_view`` reads through
:func:`~_pva.base.observer.read_los_view`) rather than touching
``observer_orientation``/``observer_los_view`` directly -- pyvisual
itself is untouched, so these wrap its degenerate-pose behavior (a
``NaN`` current roll never reaches the derived-roll setter; no
``RuntimeWarning`` escapes either reader) instead of relying on an
upstream fix.

:meth:`set_solar_north` replaces the former one-shot
``solar_north_up`` / ``set_lock_solar_north`` pair with a single
checkbox-driven toggle: on, ``add_fixed_solar_north_observer(0.0)``
(up = solar north, p-angle 0, terrain interaction style); off, plain
``enable_trackball_style`` -- **not** pyvisual's own
``remove_fixed_solar_north_observer``, which calls a pyvista method
(``disable_terrain_style``) that does not exist and raises
``AttributeError`` on a live plotter (not caught by :meth:`_safe_call`,
which only guards a *missing* method).

:meth:`apply_state` is the
Camera pane's apply: pose + the chosen focus source
(explicit / LOS / FOV) + p-angle + solar north (:meth:`apply_los_view`/
:meth:`apply_fov` stay available for composition).  The camera-state
text overlay is gone -- the Camera node never had one, and the pane's
``include`` combo/Show checkbox added a second, divergent way to
inspect state the node could not reach.

:meth:`reset` is the Camera pane's Reset button: fits the
camera to the visible scene, replacing the VTK ``r`` key OnChar binding
the app swallows (``suppress_char_events``).  It never touches the letterbox -- only an
explicit-focus :meth:`apply_state` clears that.

:meth:`set_wheel_mode` routes the mouse wheel to the view angle
(position fixed) instead of the interactor style's dolly.  The
observers live on the **raw** ``plotter.iren.interactor`` at priority
1.0 and abort the style's own handler (the mechanism
``suppress_char_events`` uses), so they hold across the trackball <->
terrain style swap.  Neither interactor style raises
``EndInteractionEvent`` for a view-angle zoom, so the handler raises it
by hand and Follow / a Track Camera holder refresh as after a drag.
With Solar north on, pyvista's terrain style dollies on the wheel
without raising it either; a passive relay pair on the same raw
interactor, at priority -1.0 (below every interactor style, so it runs
after the style's handler regardless of registration order), raises it
then.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..base.observer import (
    WHEEL_MODES,
    check_pose,
    fov_to_los,
    los_aspect,
    los_to_rmin,
    read_los_view,
    read_orientation,
    set_orientation,
)

__all__ = ["ObserverState", "CameraObserver"]

#: One wheel notch in ``"view_angle"`` mode divides (forward) or
#: multiplies (backward) ``camera.view_angle`` by this -- the same
#: arithmetic as ``vtkCamera::Zoom``, done here so a stub camera needs
#: no ``Zoom`` and the clamp is explicit.
_WHEEL_ZOOM_FACTOR = 1.1
#: ``camera.view_angle`` bounds (degrees) the wheel zoom clamps to
#: (VTK's own clamp is [1e-8, 179]; a typed View angle is not clamped).
_VIEW_ANGLE_LIMITS = (1.0, 170.0)


@dataclass(frozen=True)
class ObserverState:
    """A snapshot of ``ObserverMixin``'s pose, read by
    :meth:`CameraObserver.read` and applied by
    :meth:`CameraObserver.apply_state` (the Camera pane's apply)
    or, pose fields only, by :meth:`CameraObserver.
    apply_pose`."""

    #: Observer position, ``(r, θ, φ)`` -- R_sun / radians.
    position: tuple[float, float, float]
    #: Observer focal point, ``(r, θ, φ)`` -- R_sun / radians.
    focus: tuple[float, float, float]
    #: Observer up vector, ``(r, θ, φ)`` -- R_sun / radians.
    viewup: tuple[float, float, float]
    #: Position angle (roll about the line of sight), degrees.
    p_angle: float
    #: Line-of-sight field of view, ``(x0, x1, y0, y1)`` degrees.
    los_view: tuple[float, float, float, float]
    #: Impact radius (R_sun) :func:`~_pva.base.observer.fov_to_los`
    #: would need to reproduce ``los_view`` at the current observer
    #: distance -- derived on :meth:`CameraObserver.read` via
    #: :func:`~_pva.base.observer.los_to_rmin` (pyvisual's own
    #: ``observer_fov_view`` has no getter).
    fov_rmin: float
    #: ``camera.view_angle`` (degrees) -- the vertical view angle; what
    #: the LOS view's ``|y1 - y0|`` becomes once applied.
    view_angle: float


class CameraObserver:
    """A plain-Python get/set/follow/solar-north wrapper over a
    duck-typed ``plotter`` exposing pyvisual's ``ObserverMixin`` API.

    Parameters
    ----------
    plotter : object, optional
        Anything exposing ``observer_position`` / ``observer_focus`` /
        ``observer_viewup`` / ``observer_orientation`` /
        ``observer_los_view`` / ``observer_fov_view``,
        ``add_fixed_solar_north_observer`` / ``enable_trackball_style``,
        ``render``, and ``iren.add_observer`` / ``iren.remove_observer``
        -- default ``None`` (no plotter; every call is then a no-op).
        ``iren.interactor`` (the raw VTK interactor) is optional: without
        it the wheel routing degrades to ``False``.
    """

    def __init__(self, plotter: Any | None = None) -> None:
        self.plotter: Any | None = None
        self._follow_on = False
        self._follow_callback: Callable[[ObserverState], None] | None = None
        self._follow_observer: Any = None
        self._solar_north_on = False
        self._wheel_mode = "dolly"
        self._wheel_tags: tuple[int, int] | None = None
        self._relay_tags: tuple[int, int] | None = None
        #: The bound viewport's ``set_letterbox``, or ``None`` --
        #: injected by :meth:`set_plotter`, called by
        #: :meth:`apply_state` / :meth:`apply_los_view` /
        #: :meth:`apply_fov`.
        self._letterbox: Callable[[float | None], None] | None = None
        #: The bound viewport's coordinate frame -- ``"cartesian"`` or
        #: ``"spherical"``, injected by :meth:`set_plotter`.  On
        #: ``"spherical"``, :meth:`read`/:meth:`apply_pose`/
        #: :meth:`apply_state` read/write the plotter's own
        #: ``camera.position``/``focal_point``/``up`` directly instead
        #: of through pyvisual's ``observer_position``/``observer_focus``/
        #: ``observer_viewup`` (which always round-trip through
        #: :func:`~pyvisual.core.parsers.spherical_to_cartesian` --
        #: meaningless for a raw viewport's non-physical coordinates,
        #: "no transform anywhere").
        self._frame = "cartesian"
        if plotter is not None:
            self.set_plotter(plotter)

    # -- plotter binding -------------------------------------------------

    def set_plotter(
        self,
        plotter: Any | None,
        *,
        letterbox: Callable[[float | None], None] | None = None,
        frame: str = "cartesian",
    ) -> None:
        """Point at a new plotter, detaching Follow/solar-north from the
        old one first -- the Camera tab's own ``EndInteractionEvent``
        observer and fixed-solar-north style both live on a specific
        plotter and must never leak onto the next one.  Follow re-arms
        itself immediately on the new plotter when it was on.  The wheel
        observers (and mode) are dropped like solar north -- the Camera
        tab re-applies its per-Plotter memory -- and the terrain relay
        pair is re-installed on the new plotter.

        ``letterbox`` (the new plotter's owning viewport's
        ``set_letterbox``, the Camera tab's own injection) always
        replaces whatever was bound before -- rebinding to a different
        plotter drops the old callback unconditionally, default
        ``None`` if the caller does not pass one.  ``frame`` (the new
        viewport's own :attr:`~_pva.views.viewport.PlotViewport.frame`)
        likewise always replaces the remembered one."""
        self._detach_follow()
        self._detach_solar_north()
        self._detach_wheel()
        self._wheel_mode = "dolly"
        self._detach_wheel_relay()
        self.plotter = plotter
        self._letterbox = letterbox
        self._frame = frame
        self._attach_wheel_relay()
        if self._follow_on and plotter is not None:
            self._attach_follow()

    @property
    def frame(self) -> str:
        """The bound plotter's coordinate frame -- ``"cartesian"`` or
        ``"spherical"``, set by :meth:`set_plotter`/:meth:`set_frame`."""
        return self._frame

    def set_frame(self, frame: str) -> None:
        """Update the bound plotter's coordinate frame **in place**,
        without touching Follow/solar-north --
        :meth:`~_pva.views.viewport.PlotViewport.set_frame`
        never replaces its own ``.plotter`` (same ``QtPlot3d``/stub
        instance, just a mutated ``PLOTTER_FRAME``), so a main-viewport
        Plotter-type swap leaves ``CameraTab``'s own identity guard
        (``plotter is not self._camera.plotter``) with nothing to
        trigger on -- this is the only way :attr:`frame` (and
        :meth:`read`/:meth:`apply_pose`/:meth:`apply_state`'s raw-vs-
        converted branch) picks up the change.  Solar north is the
        caller's concern (meaningless on the new frame if it flipped to
        ``"spherical"`` -- ``CameraTab`` resets it via the ordinary
        :meth:`set_solar_north` call, mirroring what :meth:`set_plotter`
        does for a genuine plotter swap)."""
        self._frame = frame

    def _apply_letterbox(self, aspect: float | None) -> None:
        """Call the bound viewport's ``set_letterbox``, if any."""
        if self._letterbox is not None:
            self._letterbox(aspect)

    # -- read / apply pose -------------------------------------------------

    def read(self) -> ObserverState | None:
        """The plotter's current pose, or ``None`` while unattached.

        On a ``"spherical"`` viewport (:attr:`_frame`): read
        ``camera.position``/``camera.focal_point``/``camera.up``
        directly -- pyvisual's own ``observer_position``/``observer_
        focus``/``observer_viewup`` always round-trip through
        ``spherical_to_cartesian``, meaningless for a raw viewport's
        non-physical coordinates ("no transform anywhere").

        Raises
        ------
        ValueError
            The plotter's own pose is already degenerate (a non-finite
            component anywhere in ``position``/``focus``/``viewup``/
            ``p_angle``/``los_view``/``fov_rmin``/``view_angle`` -- pyvisual's roll-
            about-solar-north math (``p.observer_orientation``, read
            via :func:`~_pva.base.observer.read_orientation`) and its
            LOS-view math (``p.observer_los_view``, read via
            :func:`~_pva.base.observer.read_los_view`) each leave
            ``NaN`` behind for a degenerate pose, quietly (no
            ``RuntimeWarning``). Callers show this inline rather than
            clamping spin boxes to a ``NaN``-derived range maximum."""
        if self.plotter is None:
            return None
        p = self.plotter
        if self._frame == "spherical":
            position = tuple(float(c) for c in p.camera.position)
            focus = tuple(float(c) for c in p.camera.focal_point)
            viewup = tuple(float(c) for c in p.camera.up)
        else:
            position = tuple(float(c) for c in p.observer_position)
            focus = tuple(float(c) for c in p.observer_focus)
            viewup = tuple(float(c) for c in p.observer_viewup)
        los_view = read_los_view(p)
        state = ObserverState(
            position=position,
            focus=focus,
            viewup=viewup,
            p_angle=read_orientation(p),
            los_view=los_view,
            fov_rmin=los_to_rmin(los_view, position[0]),
            view_angle=float(p.camera.view_angle),
        )
        if not all(
            math.isfinite(v)
            for v in (
                *state.position,
                *state.focus,
                *state.viewup,
                state.p_angle,
                *state.los_view,
                state.fov_rmin,
                state.view_angle,
            )
        ):
            msg = "Camera pose is undefined (degenerate view); fields left unchanged."
            raise ValueError(msg)
        return state

    def apply_pose(self, state: ObserverState) -> bool:
        """Apply ``state``'s position, view-up, focus, then orientation
        (in that order -- position and view-up first so the derived
        orientation setter's *current* roll reflects the new pose
        before it adjusts it), then render once.

        On a ``"spherical"`` viewport: raw ``camera.position``/``.up``/
        ``.focal_point``, mirroring :meth:`read` -- and ``p_angle`` is
        left untouched (``observer_orientation`` is pyvisual's derived-
        roll property; skipped here for the same reason :meth:`
        apply_state`'s spherical branch skips it:
        this method has no production caller today, but a future one
        must not be trapped by the two methods disagreeing).  The view
        angle is not part of the pose: this method never writes it.

        Raises
        ------
        ValueError
            :func:`~_pva.base.observer.check_pose` rejects ``state``'s
            position/focus (always ``focus_matters=True`` here) --
            raised before any plotter write, on the Cartesian frame
            only; a ``"spherical"`` viewport's raw branch is never
            checked (meaningless non-physical coordinates, same as
            every other spherical-frame no-op)."""
        if self.plotter is None:
            return False
        if self._frame == "spherical":
            self.plotter.camera.position = tuple(state.position)
            self.plotter.camera.up = tuple(state.viewup)
            self.plotter.camera.focal_point = tuple(state.focus)
            return self._safe_call("render")
        check_pose(state.position, state.focus, focus_matters=True)
        self.plotter.observer_position = state.position
        self.plotter.observer_viewup = state.viewup
        self.plotter.observer_focus = state.focus
        set_orientation(self.plotter, state.p_angle)
        return self._safe_call("render")

    def apply_state(
        self, state: ObserverState, *, focus_mode: str, solar_north: bool
    ) -> bool:
        """The Camera pane's apply: ``state``'s pose + the chosen
        focus source + p-angle + solar north, then render once.

        Follows ``_PickArming.apply_camera``'s node-side apply order
        (``views/viewport.py``) -- position, then the focus source and
        roll per ``focus_mode`` -- except that the pane also applies
        the camera's current view-up before the roll (the node applies
        no up); per ``focus_mode``:

        - ``"explicit"``: ``state.focus`` then ``state.p_angle`` via
          ``observer_orientation``, then the letterbox clears
          (``None`` -- an explicit focus never constrains the aspect).
        - ``"los"``/``"fov"``: the LOS view is resolved once --
          ``state.los_view`` directly, or
          :func:`~_pva.base.observer.fov_to_los`'s conversion of
          ``state.fov_rmin`` (its ``ValueError``, an rmin not smaller
          than the observer distance, propagates so the pane can show
          it inline) -- then the pair ``state.p_angle ->
          observer_orientation`` followed by ``los ->
          observer_los_view`` runs **twice**: the derived-orientation
          setter reads the *current* focal point, and the first pass's
          LOS assignment moves it, so the second pass converges the
          roll exactly (mirrors the node path's convergence pass, same
          measured ~0.002° residual after a single pass). The
          letterbox then arms with
          :func:`~_pva.base.observer.los_aspect` of the applied
          ``los`` (always 1.0 for ``"fov"``).

        ``state.view_angle`` is written directly in ``"explicit"`` mode
        (and on a spherical viewport); in ``"los"``/``"fov"`` it is
        ignored here: the applied LOS view sets ``camera.view_angle =
        |y1 - y0|`` itself (``set_los_view_embedded``), and the Camera
        tab rewrites the LOS/rmin row from the typed angle before
        calling this.

        Solar north is (re-)applied last, idempotently, via
        :meth:`set_solar_north`.

        On a ``"spherical"`` viewport (:attr:`_frame`):
        position/view-up/focal apply raw (:meth:`read`'s mirror) and
        ``focus_mode``/solar north are ignored outright -- LOS/FOV and
        solar north both need real solar-frame Cartesian geometry a raw
        viewport does not have (a no-op, not an exception, mirroring
        ``_PickArming.apply_camera``'s node-side raw branch and the
        Camera tab's own disabled controls for the same reason).

        Raises
        ------
        ValueError
            :func:`~_pva.base.observer.check_pose` rejects ``state``'s
            position/focus -- raised before any plotter write, on the
            Cartesian frame only. ``focus_matters`` is ``True`` in
            ``"explicit"`` mode; ``False`` in ``"los"``/``"fov"`` mode,
            since there ``state.focus`` is about to be overwritten by
            the resolved LOS view, so only the polar-axis check
            applies.
        """
        if self.plotter is None:
            return False
        if self._frame == "spherical":
            self.plotter.camera.position = tuple(state.position)
            self.plotter.camera.up = tuple(state.viewup)
            self.plotter.camera.focal_point = tuple(state.focus)
            self.plotter.camera.view_angle = state.view_angle
            self._apply_letterbox(None)
            return self._safe_call("render")
        check_pose(state.position, state.focus, focus_matters=focus_mode == "explicit")
        self.plotter.observer_position = state.position
        self.plotter.observer_viewup = state.viewup
        if focus_mode == "explicit":
            self.plotter.camera.view_angle = state.view_angle
            self.plotter.observer_focus = state.focus
            set_orientation(self.plotter, state.p_angle)
            self._apply_letterbox(None)
        else:
            los = (
                state.los_view
                if focus_mode == "los"
                else fov_to_los(state.fov_rmin, state.position[0])
            )
            for _ in range(2):  # convergence pass, see the docstring above
                set_orientation(self.plotter, state.p_angle)
                self.plotter.observer_los_view = los
            self._apply_letterbox(los_aspect(los))
        self.set_solar_north(solar_north)
        return self._safe_call("render")

    def reset(self) -> ObserverState | None:
        """Reset the camera to fit the visible scene -- replaces the VTK
        ``r`` key OnChar binding swallowed by ``suppress_char_events``.
        Forwards to pyvista's own ``Plotter.reset_camera()`` (fits the visible
        bounds and renders) via :meth:`_safe_call`, so a stub lacking it
        degrades to a no-op, then returns the resulting pose via
        :meth:`read`.  Does **not** touch the letterbox -- only an
        explicit-focus :meth:`apply_state` clears it.

        ``reset_camera`` never touches roll/up, so a pose left
        degenerate by an earlier apply stays degenerate here too --
        :meth:`read`'s ``ValueError`` propagates unchanged."""
        if self.plotter is None:
            return None
        self._safe_call("reset_camera")
        return self.read()

    # -- LOS view / FOV (each own their own focal-point overwrite) --------

    def apply_los_view(self, x0: float, x1: float, y0: float, y1: float) -> bool:
        """Forward ``(x0, x1, y0, y1)`` to ``observer_los_view`` and arm
        the letterbox at its aspect."""
        if self.plotter is None:
            return False
        los = (x0, x1, y0, y1)
        self.plotter.observer_los_view = los
        self._apply_letterbox(los_aspect(los))
        return True

    def apply_fov(self, rmin: float) -> bool:
        """Forward ``rmin`` to ``observer_fov_view`` and arm the
        letterbox at aspect 1.0 (a FOV view is always square); a
        ``ValueError`` (impact radius not smaller than
        the observer distance) propagates -- the Camera tab shows it on
        an inline error label rather than raising."""
        if self.plotter is None:
            return False
        self.plotter.observer_fov_view = rmin
        self._apply_letterbox(1.0)
        return True

    # -- solar north ---------------------------------------------------------

    def set_solar_north(self, on: bool) -> bool:
        """On: up = solar north, p-angle 0, terrain interaction style
        (``add_fixed_solar_north_observer(0.0)``).  Off: plain
        trackball style (``enable_trackball_style``) -- pyvisual's
        ``remove_fixed_solar_north_observer`` calls a pyvista method
        that does not exist (``disable_terrain_style``), so it is
        never used (module docstring)."""
        self._solar_north_on = on
        if on:
            return self._safe_call("add_fixed_solar_north_observer", 0.0)
        return self._safe_call("enable_trackball_style")

    # -- scroll wheel (own priority-1.0 observers on the raw interactor) ----

    @property
    def wheel_mode(self) -> str:
        """``"dolly"`` (default) or ``"view_angle"`` -- :meth:`set_wheel_mode`."""
        return self._wheel_mode

    def set_wheel_mode(self, mode: str) -> bool:
        """Route the mouse wheel: ``"dolly"`` leaves the interactor style's
        own zoom alone; ``"view_angle"`` installs a priority-1.0 observer
        pair (``MouseWheelForwardEvent``/``MouseWheelBackwardEvent``) on
        the **raw** ``plotter.iren.interactor`` that aborts the style's
        handler (same mechanism as ``views/viewport.py``'s
        ``suppress_char_events``, so it survives the terrain/trackball
        style swaps), zooms the view angle (:meth:`zoom_view_angle`),
        renders, and raises ``EndInteractionEvent`` on the interactor so
        Follow and a Track Camera holder refresh exactly as after a drag.
        Idempotent; the mode is remembered even when no raw interactor
        is reachable (a stub, no plotter) -- returns ``False`` then, like
        :meth:`set_solar_north`.  ``ValueError`` for an unknown mode."""
        if mode not in WHEEL_MODES:
            raise ValueError(f"wheel mode must be one of {list(WHEEL_MODES)}; got {mode!r}")
        self._wheel_mode = mode
        if mode == "view_angle":
            return self._attach_wheel()
        return self._detach_wheel()

    def zoom_view_angle(self, factor: float) -> bool:
        """One wheel notch: ``camera.view_angle /= factor`` clamped to
        ``_VIEW_ANGLE_LIMITS`` (``factor > 1`` narrows = zoom in), or
        ``camera.parallel_scale /= factor`` under parallel projection
        (``vtkCamera::Zoom``'s rule); position/focal point untouched;
        then render.  ``False`` with no plotter or no ``camera``."""
        camera = getattr(self.plotter, "camera", None) if self.plotter is not None else None
        if camera is None:
            return False
        if getattr(camera, "parallel_projection", False):
            camera.parallel_scale = float(camera.parallel_scale) / factor
        else:
            lo, hi = _VIEW_ANGLE_LIMITS
            camera.view_angle = min(hi, max(lo, float(camera.view_angle) / factor))
        return self._safe_call("render")

    def _raw_interactor(self) -> Any | None:
        iren = getattr(self.plotter, "iren", None) if self.plotter is not None else None
        return getattr(iren, "interactor", None) if iren is not None else None

    def _attach_wheel(self) -> bool:
        if self._wheel_tags is not None:
            return True
        raw = self._raw_interactor()
        if raw is None:
            return False
        tags: list[int] = []

        def _forward(obj: Any, _event: str) -> None:
            self._on_wheel(obj, tags[0], _WHEEL_ZOOM_FACTOR)

        def _backward(obj: Any, _event: str) -> None:
            self._on_wheel(obj, tags[1], 1.0 / _WHEEL_ZOOM_FACTOR)

        tags.append(raw.AddObserver("MouseWheelForwardEvent", _forward, 1.0))
        tags.append(raw.AddObserver("MouseWheelBackwardEvent", _backward, 1.0))
        self._wheel_tags = (tags[0], tags[1])
        return True

    def _on_wheel(self, raw: Any, tag: int, factor: float) -> None:
        raw.GetCommand(tag).AbortFlagOn()
        self.zoom_view_angle(factor)
        raw.InvokeEvent("EndInteractionEvent")

    def _detach_wheel(self) -> bool:
        if self._wheel_tags is None:
            return False
        raw = self._raw_interactor()
        if raw is not None:
            for tag in self._wheel_tags:
                raw.RemoveObserver(tag)
        self._wheel_tags = None
        return raw is not None

    # -- terrain-style wheel relay (Solar north on: no EndInteractionEvent) --

    def _attach_wheel_relay(self) -> bool:
        """pyvista's terrain style (behind ``add_fixed_solar_north_observer``)
        dollies on the wheel through a style-level observer that never
        raises ``EndInteractionEvent``, so Follow/Track Camera miss wheel
        zooms with Solar north on.  A passive pair on the raw interactor at
        priority -1.0 -- below every interactor style's default 0.0, so it
        runs after the style's handler (the dolly is done) whatever the
        registration order -- raises it only while
        :attr:`_solar_north_on` (the trackball style already raises its
        own; the view-angle handler above aborts before this runs)."""
        raw = self._raw_interactor()
        if raw is None:
            return False

        def _relay(obj: Any, _event: str) -> None:
            if self._solar_north_on:
                obj.InvokeEvent("EndInteractionEvent")

        self._relay_tags = tuple(
            raw.AddObserver(event, _relay, -1.0)
            for event in ("MouseWheelForwardEvent", "MouseWheelBackwardEvent")
        )
        return True

    def _detach_wheel_relay(self) -> bool:
        if self._relay_tags is None:
            return False
        raw = self._raw_interactor()
        if raw is not None:
            for tag in self._relay_tags:
                raw.RemoveObserver(tag)
        self._relay_tags = None
        return raw is not None

    # -- follow (own EndInteractionEvent observer) --------------------------

    def set_follow(
        self, on: bool, callback: Callable[[ObserverState], None] | None = None
    ) -> bool:
        """Toggle Follow (the Camera pane keeps it always on): re-read
        the pose after every camera gesture (``EndInteractionEvent``)
        and hand it to ``callback``.  Uses its **own** observer on
        ``plotter.iren`` -- separate from
        ``_PickArming``'s camera-event observer, so the two never
        clobber each other.  A gesture that leaves the pose degenerate
        (:meth:`read` raising ``ValueError``) is silently skipped --
        ``callback`` is not invoked and the caller's last-known fields
        stay put."""
        if on:
            self._follow_on = True
            if callback is not None:
                self._follow_callback = callback
            return self._attach_follow()
        self._follow_on = False
        return self._detach_follow()

    def _attach_follow(self) -> bool:
        self._detach_follow()
        if self.plotter is None or self._follow_callback is None:
            return False
        iren = getattr(self.plotter, "iren", None)
        if iren is None:
            return False
        callback = self._follow_callback

        def _on_end_interaction(*_args: Any) -> None:
            try:
                state = self.read()
            except ValueError:
                return
            if state is not None:
                callback(state)

        self._follow_observer = iren.add_observer(
            "EndInteractionEvent", _on_end_interaction
        )
        return True

    def _detach_follow(self) -> bool:
        if self._follow_observer is None:
            return False
        iren = getattr(self.plotter, "iren", None) if self.plotter is not None else None
        removed = False
        if iren is not None:
            iren.remove_observer(self._follow_observer)
            removed = True
        self._follow_observer = None
        return removed

    def _detach_solar_north(self) -> bool:
        """On plotter switch: only when solar north was on, restore
        trackball style on the **old** plotter (before ``set_plotter``
        reassigns ``self.plotter``) and clear the flag -- the new
        plotter is never touched (the Camera tab's checkbox resets to
        unchecked)."""
        if not self._solar_north_on:
            return False
        self._solar_north_on = False
        return self._safe_call("enable_trackball_style")

    # -- internals -----------------------------------------------------------

    def _safe_call(self, name: str, *args: Any, **kwargs: Any) -> bool:
        """Call ``getattr(self.plotter, name)(*args, **kwargs)``,
        degrading to a no-op ``False`` when there is no plotter or the
        plotter lacks ``name``."""
        if self.plotter is None:
            return False
        method = getattr(self.plotter, name, None)
        if method is None:
            return False
        method(*args, **kwargs)
        return True
