"""Render payload dataclasses: the Qt-free products of one Plot / Camera
evaluation (SCHEMA, "Leaves").

Plain payload dataclasses, like ``primitives.py`` / ``dataset.py`` — no
node logic here, so ``nodes/abc.py`` (``kind_of``) and
``nodes/leaves.py`` (the Plot / Camera nodes that produce them) can both
import this module at module level with no import cycle.  The
viewport is the sole executor of the specs produced here; the rtp → xyz
transformation and the float32 render-dtype conversion happen inside
that viewport boundary — never here, and never in the graph.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import astropy.units as u
import numpy as np

__all__ = ["RenderSpec", "CameraSpec", "select_value_array"]


@dataclass(frozen=True)
class RenderSpec:
    """The Qt-free product of one Plot evaluation.

    The viewport executes it: ``getattr(plot3d, call)(r, t, p,
    data, **args, **passthrough)``, pulling the coordinate and value
    arrays out of :attr:`data`.  The rtp → xyz transformation and the
    float32 render-dtype conversion happen inside that ``add_*`` call at
    the viewport boundary — never here, and never in the graph.

    Parameters
    ----------
    node_id : int
        The owning Plot node's id (one actor per node).
    call : str
        The ``Plot3d`` method name (``'add_2d_slice'``,
        ``'add_fieldlines'``, ...).
    data : object
        The payload reference — the input `GridDataset` / `StackDataset`
        itself, unconverted.
    args : mapping of str to object
        The declared argument values of the dispatched call (``dataid``,
        ``axis``, ``slice_type``, ``method``); blank parameters are
        absent (engine defaults stand). ``coloring`` is not a declared
        Parameter — for ``add_fieldlines`` it is injected by
        ``PlotNode.evaluate`` from the ``polarity``/``random`` rows
        (``fieldline_coloring``, ``nodes/leaves.py``).
    passthrough : mapping of str to object
        Sparse ``add_mesh`` / ``add_volume`` keyword overrides — only
        entries the user has changed (``cmap``, ``clim``, ``opacity``,
        ...).
    visible : bool
        The node's show/hide toggle at evaluation time.
    solid : bool
        Solid color mode (the Plot node's ``color_by`` row set to
        ``'solid'``) — the viewport ships no value array (SCHEMA §
        Plot relevance).  Default False.
    colors : ndarray or None
        Explicit per-cell or per-point RGBA rows (``color_by``
        ``'rgba'``) — always ``(N, 4)`` float64 in ``[0, 1]``, resolved
        by :meth:`~_pva.base.nodes.leaves.PlotNode.evaluate` from the
        ``colors`` port's payload (:func:`~_pva.base.nodes.leaves.
        colors_rows`).  ``None`` (the default) means no explicit
        coloring — the ordinary ``dataid``/``cmap`` scalar-coloring
        path applies instead.  Honored at the viewport boundary
        (``views/viewport.py``'s ``render_call_arrays``/
        ``render_call_kwargs``): ``data`` ships ``None`` alongside a
        non-``None`` ``colors`` (mirroring :attr:`solid`), and
        ``colors`` converts to uint8 and rides as ``add_mesh``'s
        ``scalars=``/``rgb=True`` keywords.
    colors_on : str or None
        ``'cells'`` or ``'points'`` — which of the rendered geometry's
        counts :attr:`colors` has one row per (the count-matching
        rule); ``None`` iff :attr:`colors` is ``None`` too.  Selects
        ``add_mesh``'s ``preference=`` keyword.
    """

    node_id: int
    call: str
    data: object
    args: Mapping[str, Any] = field(default_factory=dict)
    passthrough: Mapping[str, Any] = field(default_factory=dict)
    visible: bool = True
    solid: bool = False
    colors: np.ndarray | None = None
    colors_on: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", MappingProxyType(dict(self.args)))
        object.__setattr__(
            self, "passthrough", MappingProxyType(dict(self.passthrough))
        )


@dataclass(frozen=True)
class CameraSpec:
    """The Qt-free product of one Camera evaluation.

    All positional properties are (r, t, p) triples per the coordinate
    convention; the viewport converts to Cartesian at the plotter
    boundary, like any actor.  ``None`` means "leave the plotter's
    current value".

    Parameters
    ----------
    node_id : int
        The owning Camera node's id.
    position, focal, up : tuple of float or None
        Camera position, focal point, and up vector, each in rtp.
        ``focal`` is populated only in ``"explicit"`` focus mode
        (``None`` otherwise -- ``focus_mode``/``los_view``/``fov_rmin``
        govern the focal point instead).
    active : bool
        The single-active toggle's state at evaluation time.
    focus_mode : str
        One of :data:`~_pva.base.observer.FOCUS_MODES` -- which of
        ``focal`` (explicit), ``los_view``, or ``fov_rmin`` supplies the
        focal point.
    los_view : tuple of float or None
        ``(x0, x1, y0, y1)`` degrees -- the line-of-sight view applied
        via ``set_los_view_embedded`` when ``focus_mode`` is ``"los"``.
    fov_rmin : float or None
        Impact radius (R_sun) applied via
        ``_pva.base.observer.fov_to_los`` when ``focus_mode`` is
        ``"fov"``.
    p_angle : float or None
        Position angle (roll about the line of sight), degrees --
        applied via ``observer_orientation`` whenever not ``None``,
        independent of ``focus_mode``.
    """

    node_id: int
    position: tuple[float, float, float] | None
    focal: tuple[float, float, float] | None
    up: tuple[float, float, float] | None
    active: bool
    focus_mode: str = "explicit"
    los_view: tuple[float, float, float, float] | None = None
    fov_rmin: float | None = None
    p_angle: float | None = None


# ---------------------------------------------------------------------------
# Value-array selection (multi-value grids/stacks)
# ---------------------------------------------------------------------------


def _strip_unit_suffix(name: str) -> str:
    """``name`` with a trailing ``" [unit]"`` display suffix (the
    Plot ``dataid`` default's own formatting, ``nodes/leaves.
    _dataid_default``) removed, if present."""
    if name.endswith("]") and " [" in name:
        return name.rsplit(" [", 1)[0]
    return name


def select_value_array(payload: object, dataid: str | None) -> tuple[str, Any] | None:
    """The ``(name, Quantity)`` value array ``dataid`` selects off a
    GridDataset/StackDataset/VolumeDataset-shaped payload (duck-typed
    via its ``values`` mapping), or the first one (insertion order)
    when ``dataid`` is blank or names no member of ``values``.

    A multi-value grid/stack carries more than one addressable value
    array; a blank/unrecognized ``dataid`` (the common case for a
    scalar-variant payload, whose default ``dataid`` names its sole
    array anyway) falls back to the first. A stack/surface with **no**
    value arrays but a time scale falls back to
    ``("time", <broadcast time, day>)`` instead -- this is the one
    thing that lets a values-less, time-bearing stack (an ephemeris
    track, a spacecraft launch-point set) render colored by time
    rather than solid. ``None`` when the payload carries no value
    array *and* no time scale (a mesh-variant grid).

    Shared by ``views.viewport.render_call_arrays`` (which array a
    Plot actually renders) and ``nodes.leaves._colored_array`` (which
    array a Plot colors by) -- both trims must agree, or a Plot could
    color by one array while rendering another.
    """
    values = getattr(payload, "values", None)
    if not values:
        time = getattr(payload, "time", None)
        if time is not None:
            from .stacktime import broadcast_time

            return "time", u.Quantity(broadcast_time(payload), u.day)
        return None
    name = _strip_unit_suffix(dataid) if dataid else None
    if name not in values:
        name = next(iter(values))
    return name, values[name]
