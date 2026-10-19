"""Shared, Qt-free camera-focus math: the pure geometry the Camera node
(``base/nodes/leaves.py``) and the Camera pane (``views/camera.py``,
``views/camera_tab.py``) both need to translate between a
line-of-sight (LOS) angular view and a field-of-view (FOV) expressed
as a minimum impact radius, plus :func:`check_pose`'s degenerate-pose
guard and :func:`set_orientation`/:func:`read_orientation`/
:func:`read_los_view`'s wrapping of pyvisual's own derived-roll
surface, without importing pyvisual/pyvista/Qt.

Both the node's apply path (``views/viewport.py``'s ``_PickArming.
apply_camera``) and the pane's apply path (``views/camera.py``'s
``CameraObserver.apply_state``) still hand the resolved LOS tuple to
pyvisual's own ``observer_los_view`` setter (via ``set_los_view_embedded``
or the mixin's own property) to actually place the focal point on the
Thomson sphere -- this module only does the ``rmin`` <-> LOS angle
conversion pyvisual's own ``observer_fov_view`` does internally (and,
for the getter direction, does not do at all -- there is no FOV getter,
SCHEMA).

numpy only: no pyvisual, pyvista, or Qt import, so both call sites (one
base, one view) can depend on it without pulling anything heavy in.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np

__all__ = [
    "FOCUS_MODES",
    "FOCUS_MODE_LABELS",
    "VIEW_MODE_ORDER",
    "WHEEL_MODES",
    "check_pose",
    "fov_to_los",
    "los_aspect",
    "los_to_rmin",
    "los_view_angle",
    "read_los_view",
    "read_orientation",
    "rmin_to_view_angle",
    "scale_los_to_view_angle",
    "set_orientation",
    "view_angle_to_rmin",
]

#: The Camera node's three focus sources (declaration order == the
#: node's ``focus_mode`` choice list).
FOCUS_MODES: tuple[str, str, str] = ("explicit", "los", "fov")

#: ``FOCUS_MODES`` -> its View-dropdown display label.
FOCUS_MODE_LABELS: dict[str, str] = {
    "explicit": "Explicit Focus",
    "los": "Line of Sight",
    "fov": "Field of View",
}

#: The Camera pane's View-dropdown item order.  The node's choice list
#: keeps :data:`FOCUS_MODES`' order; only the pane uses this one.
VIEW_MODE_ORDER: tuple[str, str, str] = ("fov", "los", "explicit")

#: The Camera pane's scroll-wheel routing: ``"dolly"`` (the interactor
#: style's own zoom, the default) or ``"view_angle"`` (the wheel changes
#: ``camera.view_angle`` with the position fixed).  Saved per Plotter in
#: the session's ``viewports`` entry (``wheel``).
WHEEL_MODES: tuple[str, str] = ("dolly", "view_angle")


def _spherical_to_cartesian(rtp: tuple[float, float, float]) -> tuple[float, float, float]:
    """``(r, theta, phi)`` (R_sun/rad) -> ``(x, y, z)``, matching
    pyvisual's own ``utils.geometry.spherical_to_cartesian`` convention
    (colatitude ``theta`` from ``+z``) -- reimplemented here (rather
    than imported) to keep this module numpy-only."""
    r, t, p = rtp
    return (r * np.sin(t) * np.cos(p), r * np.sin(t) * np.sin(p), r * np.cos(t))


def check_pose(
    position: tuple[float, float, float],
    focus: tuple[float, float, float],
    *,
    focus_matters: bool = True,
) -> None:
    """Reject an observer pose that would leave the camera roll (and
    hence ``camera.up``) undefined -- called before any plotter write
    by :meth:`~_pva.views.camera.CameraObserver.apply_pose` and
    :meth:`~_pva.views.camera.CameraObserver.apply_state`, so a bad apply
    from the Camera pane never reaches pyvisual's ``observer_*``
    setters, whose degenerate-pose behavior
    (``pyvisual.core.mixins.ObserverMixin``) leaves ``NaN`` in
    ``camera.up``.

    Parameters
    ----------
    position, focus : tuple of float
        ``(r, theta, phi)`` in R_sun/radians.
    focus_matters : bool, optional
        Whether ``focus`` coinciding with ``position`` is itself an
        error -- ``True`` (the default) for an explicit focal point;
        ``False`` when the caller (a LOS/FOV apply) is about to overwrite
        ``focus`` anyway, so only the polar-axis check applies.

    Raises
    ------
    ValueError
        ``position``'s colatitude is (within tolerance) ``0`` or
        ``pi`` -- the view direction is then parallel to solar north
        and the p-angle relative to it is undefined
        (``camera_roll_wrt_solar_north``'s documented NaN contract,
        ``pyvisual.utils.geometry``). Or, when ``focus_matters``,
        ``focus`` and ``position`` are the same point in Cartesian
        (R_sun apart, ``atol=1e-9``) -- the line of sight has zero
        length and no direction.
    """
    _, theta, _ = position
    if abs(np.sin(theta)) < 1e-6:
        msg = (
            "Position lies on the polar axis (theta = 0 or pi): the "
            "p-angle relative to solar north is undefined; nudge theta."
        )
        raise ValueError(msg)
    if focus_matters and np.allclose(
        _spherical_to_cartesian(position), _spherical_to_cartesian(focus), atol=1e-9
    ):
        msg = "Focus coincides with Position: the line of sight is undefined."
        raise ValueError(msg)


@contextlib.contextmanager
def _quiet_invalid() -> Iterator[None]:
    """Suppress the ``RuntimeWarning``/``invalid value`` noise
    pyvisual's derived-roll math (``camera_roll_wrt_solar_north``,
    ``ObserverMixin.observer_los_view``'s getter) emits dividing by a
    near-zero norm for a degenerate pose -- the callers below only
    want the resulting ``NaN``, never the warning."""
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def set_orientation(plotter: Any, p_angle: float) -> None:
    """Set ``plotter``'s position angle without ever writing ``NaN``
    into ``camera.roll``/``camera.up``.

    pyvisual's own ``observer_orientation`` setter
    (``pyvisual.core.mixins.ObserverMixin``) adjusts the camera roll
    *relative to* the current derived roll
    (``camera_roll_wrt_solar_north``), which is undefined (``NaN``) for
    a view direction along solar north -- going through that setter
    with a ``NaN`` current roll poisons ``camera.roll`` permanently.
    This reads the current roll first; when it is finite, the plotter's
    own setter runs as normal (and renders). When it is not, the
    solar-north reference is meaningless here, so ``p_angle`` is added
    straight onto ``camera.roll`` instead -- a plain relative
    adjustment, bypassing the derived-roll setter entirely.

    Parameters
    ----------
    plotter : object
        Anything exposing pyvisual's ``observer_orientation`` property
        and a ``camera.roll`` float (a live plotter, or a duck-typed
        test stub).
    p_angle : float
        Degrees to apply -- an absolute position angle when the current
        roll is defined, otherwise a plain increment to ``camera.roll``.
    """
    with _quiet_invalid():
        current = plotter.observer_orientation.p_angle
    if np.isfinite(current):
        plotter.observer_orientation = p_angle
    else:
        plotter.camera.roll += p_angle


def read_orientation(plotter: Any) -> float:
    """``plotter.observer_orientation.p_angle``, with no
    ``RuntimeWarning`` escaping for a degenerate pose (view direction
    along solar north) -- the read-out is whatever pyvisual computed,
    possibly ``NaN``; :meth:`~_pva.views.camera.CameraObserver.read`'s
    own finite guard is what turns that into a user-facing error."""
    with _quiet_invalid():
        return float(plotter.observer_orientation.p_angle)


def read_los_view(plotter: Any) -> tuple[float, float, float, float]:
    """``plotter.observer_los_view``, with no ``RuntimeWarning``
    escaping for a degenerate pose (focus coinciding with position) --
    the read-out is whatever pyvisual computed, possibly containing
    ``NaN``; :meth:`~_pva.views.camera.CameraObserver.read`'s own
    finite guard is what turns that into a user-facing error."""
    with _quiet_invalid():
        return tuple(float(c) for c in plotter.observer_los_view)


def fov_to_los(rmin: float, d_obs: float) -> tuple[float, float, float, float]:
    """The symmetric-square LOS view ``(-a, a, -a, a)`` (degrees) whose
    edge lines of sight graze impact radius ``rmin`` (R_sun) for an
    observer at distance ``d_obs`` (R_sun): ``a = degrees(asin(rmin /
    d_obs))`` -- the special case of ``observer_fov_view``'s setter
    (``pyvisual.core.mixins.ObserverMixin``), factored out as a pure
    function so both apply paths (and this module's own inverse,
    :func:`los_to_rmin`) can validate/derive it headless.

    Raises
    ------
    ValueError
        ``rmin < 0`` or ``rmin >= d_obs`` (an impact radius at or
        beyond the observer is geometrically impossible).
    """
    if rmin < 0 or rmin >= d_obs:
        raise ValueError(
            f"FOV rmin {rmin:.2f} R_sun must be smaller than the observer "
            f"distance {d_obs:.2f} R_sun"
        )
    a = float(np.degrees(np.arcsin(rmin / d_obs)))
    return (-a, a, -a, a)


def los_to_rmin(los: tuple[float, float, float, float], d_obs: float) -> float:
    """The impact radius (R_sun) :func:`fov_to_los` would need to
    reproduce ``los``'s vertical extent at observer distance ``d_obs``
    -- ``fov_to_los``'s inverse, since pyvisual's own
    ``observer_fov_view`` has no getter (SCHEMA): ``d_obs * sin(radians(
    los_view_angle(los) / 2))``.  Used by the Camera pane to fill the
    FOV rmin spin from the live camera's LOS view."""
    return float(d_obs * np.sin(np.radians(los_view_angle(los) / 2)))


def los_view_angle(los: tuple[float, float, float, float]) -> float:
    """The vertical LOS view angle (degrees) ``|y1 - y0|`` --
    ``camera.view_angle``'s value once ``los`` is applied
    (``ObserverMixin.observer_los_view``'s setter, ``set_los_view_embedded``)."""
    _x0, _x1, y0, y1 = los
    return float(abs(y1 - y0))


def los_aspect(los: tuple[float, float, float, float]) -> float | None:
    """The horizontal:vertical aspect ratio ``abs(x1 - x0) / abs(y1 -
    y0)`` of an LOS view -- what a letterboxed viewport
    (``views/viewport.py``'s :func:`~_pva.views.viewport.
    letterbox_margins`) must honor for the applied ``los`` to render at
    its typed extent instead of whatever aspect the widget happens to
    be.  ``None`` when the vertical extent is zero (a degenerate LOS,
    aspect undefined) -- the caller then clears the letterbox rather
    than raising."""
    x0, x1, y0, y1 = los
    dy = abs(y1 - y0)
    if dy == 0:
        return None
    return abs(x1 - x0) / dy


def view_angle_to_rmin(angle: float, d_obs: float) -> float:
    """``d_obs * sin(radians(angle / 2))`` -- the FOV impact radius (R_sun)
    whose square view spans vertical view angle ``angle`` (degrees) at
    observer distance ``d_obs`` (R_sun); :func:`los_to_rmin` of a LOS of
    that height."""
    return float(d_obs * np.sin(np.radians(angle / 2)))


def rmin_to_view_angle(rmin: float, d_obs: float) -> float:
    """``2 * degrees(asin(rmin / d_obs))`` -- :func:`view_angle_to_rmin`'s
    inverse; raises :func:`fov_to_los`'s ``ValueError`` for ``rmin < 0``
    or ``rmin >= d_obs``."""
    return los_view_angle(fov_to_los(rmin, d_obs))


def scale_los_to_view_angle(
    los: tuple[float, float, float, float], angle: float
) -> tuple[float, float, float, float]:
    """``los`` rescaled about its center so its vertical extent is
    ``angle`` (degrees), the horizontal extent scaled by the same signed
    aspect ``(x1 - x0) / (y1 - y0)`` (1.0 when ``y1 == y0``); each
    extent keeps its sign."""
    x0, x1, y0, y1 = los
    dy = y1 - y0
    aspect = (x1 - x0) / dy if dy else 1.0
    half_y = angle / 2 if dy >= 0 else -angle / 2
    half_x = aspect * half_y
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (cx - half_x, cx + half_x, cy - half_y, cy + half_y)
