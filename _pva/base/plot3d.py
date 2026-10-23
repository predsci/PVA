"""Qt-free plotting core: pure ``RenderSpec``/``CameraSpec`` application,
the pyvisual ``Plot3d`` behavior common to a Qt-embedded and an offscreen
plotter, and the offscreen twin of ``views.viewport.PlotViewport``.

Imports pyvista / pyvisual / numpy only -- never PySide6 or pyvistaqt --
so this module (and everything it needs at call time, one deferred
import in :func:`scalar_bar_position` aside) is safe to import from a
headless ``multiprocessing`` worker or the CLI without ever pulling in
Qt.

:class:`PvaPlotMixin` carries the pyvisual ``Plot3d`` API overrides
(``add_mesh`` / ``add_composite`` / ``add_surface_mesh`` /
``add_mesh_dataset``, the rtp -> xyz plotter boundary) that are common
to both the Qt-embedded plotter (``views.viewport.QtPlot3d``) and
:class:`OffscreenPlot3d` here; :func:`apply_camera_spec` and
:func:`apply_plotter_params` are the camera-application and
Plotter-settings logic factored out so both the live app and a headless
runner drive the exact same code; :class:`OffscreenViewport` is the
offscreen actor-lifecycle twin of ``PlotViewport``, minus every
Qt-widget and pending/opacity concern that has no headless meaning.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv
from pyvisual.core.mixins import (
    GeometryMixin,
    GridMeshMixin,
    ObserverMixin,
    StackMeshMixin,
)
from pyvisual.core.parsers import (
    apply_mesh_transform,
    parse_data,
    parse_stack_mesh,
    spherical_to_cartesian,
    validate_mesh_type,
)
from pyvisual.utils.geometry import cartesian_to_spherical, clip_angle, thompson_sphere

from .dataset import GridDataset, StackDataset, VolumeDataset
from .gridlines import GridLinesSpec
from .camera_pose import (  # noqa: F401
    CameraPose,
    apply_pose,
    pose_from_entry,
    pose_to_entry,
    read_pose,
)
from .mesh import MeshDataset
from .nodes.plotter import PlotterNode
from .observer import fov_to_los, los_aspect, set_orientation
from .plotter_theme import PLOTTER_SPECS, plotter_value, theme_set
from .render import CameraSpec, RenderSpec, _strip_unit_suffix, select_value_array

__all__ = [
    "render_call_arrays",
    "render_call_kwargs",
    "rgba_to_uint8",
    "surface_polydata",
    "scalar_bar_position",
    "apply_scalar_bar_fonts",
    "apply_plotter_theme",
    "purge_scalar_bars",
    "letterbox_margins",
    "letterbox_width",
    "set_los_view_embedded",
    "PvaPlotMixin",
    "OffscreenPlot3d",
    "apply_camera_spec",
    "apply_plotter_params",
    "CameraPose",
    "read_pose",
    "apply_pose",
    "pose_to_entry",
    "pose_from_entry",
    "OffscreenViewport",
]


# ---------------------------------------------------------------------------
# RenderSpec -> call arguments (pure, headless-testable)
# ---------------------------------------------------------------------------


def render_call_arrays(spec: RenderSpec) -> tuple[Any, ...]:
    """Pull the positional call arguments out of a spec.

    Every ``Plot3d.add_*`` call shares the positional head
    ``(r, t, p, data=None, /)``: a grid contributes its three 1-D
    scales and one value array; a stack contributes its point arrays and
    one value array.  The value array is the one named by
    ``spec.args.get('dataid')`` (:func:`~_pva.base.render.
    select_value_array`), falling back to the first (insertion order)
    when ``dataid`` is blank or names no member -- a scalar-variant
    payload has just the one to fall back to, but a vector/multi grid's
    several arrays actually select on ``dataid`` this way.  Mesh variants
    carry no value array (``data`` is ``None``; finer selection composes
    upstream via Extract / the component machinery).  A `MeshDataset`
    payload (``add_mesh_dataset``) instead returns its native mesh
    as the **single** positional argument -- ``QtPlot3d.add_mesh_dataset``
    has its own ``(mesh, /, ...)`` signature, not the ``(r, t, p, data)``
    one every other ``add_*`` call shares.  A `VolumeDataset` payload
    (``add_volume_dataset``) likewise returns one positional argument --
    its fresh `~pyvista.ImageData` (:meth:`~_pva.base.dataset.
    VolumeDataset.to_image_data`).

    Arrays are handed over **unconverted** -- raw values in their
    source dtype, rtp coordinates -- because the rtp -> xyz transform
    and the float32 render-dtype conversion happen inside the pyvisual
    ``add_*`` call itself (SCHEMA, Coordinate/Numeric conventions).

    Solid color mode (``spec.solid``) ships no value array -- ``data``
    comes back ``None``; pyvista's own rule (``add_mesh`` only
    auto-selects scalars when ``color is None``) then lets an explicit
    ``color`` win once no ``scalars=`` reaches the call.  Explicit RGBA
    coloring (``spec.colors is not None``) ships no value
    array either -- the colors themselves reach pyvista as
    ``scalars=``/``rgb=True`` instead (:func:`render_call_kwargs`).

    Returns
    -------
    tuple
        ``(mesh,)`` for a `MeshDataset` payload, ``(image,)`` for a
        `VolumeDataset` payload; ``(r, t, p, data)`` otherwise --
        callers dispatch with ``method(*args, **kwargs)`` either way.

    Raises
    ------
    TypeError
        If the spec's payload is not a Mesh/Volume/Grid/Stack dataset.
    """
    payload = spec.data
    if isinstance(payload, MeshDataset):
        return (payload.mesh,)
    if isinstance(payload, VolumeDataset):
        return (payload.to_image_data(),)
    if isinstance(payload, GridDataset):
        r, t, p = (scale.value for scale in payload.scales)
    elif isinstance(payload, StackDataset):
        r, t, p = payload.r.value, payload.t.value, payload.p.value
    else:
        raise TypeError(
            f"RenderSpec for node {spec.node_id} carries "
            f"{type(payload).__name__}; expected MeshDataset, "
            "VolumeDataset, GridDataset, or StackDataset"
        )
    data: np.ndarray | None = None
    selection = select_value_array(payload, spec.args.get("dataid"))
    if selection is not None:
        data = selection[1].value
    if spec.solid or spec.colors is not None:
        data = None
    return r, t, p, data


def render_call_kwargs(spec: RenderSpec, *, first_actor: bool) -> dict[str, Any]:
    """Compose the keyword arguments for one dispatched ``add_*`` call.

    Camera preservation: ``reset_camera=True`` only when ``first_actor``
    (the viewport's one-shot first fit -- the camera at startup has
    never fitted anything); every later add leaves the
    user's view alone (``reset_camera=False``).  The dict is built
    ``reset_camera`` first, then ``spec.args``, then ``spec.passthrough``
    layered on top, so a ``"reset_camera"`` key in either would win over
    this policy -- no Plot render-option row sets one today (SCHEMA §
    Plot relevance), but the merge order leaves the seam open for a
    future one that does.

    Explicit RGBA coloring (``spec.colors is not None``)
    layers three more keywords on top of everything above, always
    winning: ``scalars=`` (the colors, converted to uint8 via
    :func:`rgba_to_uint8`), ``rgb=True``, and ``preference=`` (``'cell'``
    or ``'point'`` from :attr:`~_pva.base.render.RenderSpec.colors_on``)
    -- rgba mode's own relevance rules (SCHEMA § Plot relevance)
    already keep ``cmap``/``clim``/``show_scalar_bar`` out of
    ``spec.passthrough``, so nothing here conflicts.
    """
    kwargs = {
        "reset_camera": first_actor,
        **spec.args,
        **spec.passthrough,
    }
    if spec.colors is not None:
        kwargs["scalars"] = rgba_to_uint8(spec.colors)
        kwargs["rgb"] = True
        kwargs["preference"] = "cell" if spec.colors_on == "cells" else "point"
    return kwargs


def rgba_to_uint8(colors: np.ndarray) -> np.ndarray:
    """``colors`` (``(N, 4)`` float64 in ``[0, 1]``) clipped and rounded
    to uint8 0-255 -- the uint8-conversion rule at the viewport boundary
    (SCHEMA § Plot relevance), next to the float32 render-dtype
    rule."""
    clipped = np.clip(np.asarray(colors, dtype=np.float64), 0.0, 1.0)
    return np.rint(clipped * 255.0).astype(np.uint8)


def surface_polydata(
    r: np.ndarray,
    t: np.ndarray,
    p: np.ndarray,
    faces: np.ndarray,
    data: np.ndarray | None,
    dataid: str,
    *,
    frame: str = "cartesian",
) -> pv.PolyData:
    """Build a native-faces `~pyvista.PolyData` from a `SurfaceDataset`'s
    raw arrays (pure, headless-testable -- the ``add_surface_mesh``
    plotter boundary factored out for its own test coverage).

    Unlike the other pyvisual ``add_*`` builders (which keep points in
    their native frame and stamp ``user_dict['MESH_FRAME']`` for a
    deferred conversion at ``add_mesh`` time), this helper converts
    ``(r, t, p)`` to Cartesian itself when ``frame == "cartesian"``
    (``faces`` already indexes the points positionally, so there is no
    benefit to deferring) -- then stamps ``MESH_FRAME='cartesian'``
    (the `build_thompson_sphere` convention) so :meth:`QtPlot3d.add_mesh`
    treats it as a no-op transform.  ``frame == "spherical"``
    (:class:`~_pva.base.nodes.plotter.RTPPlotterNode`, "no transform
    anywhere") skips the conversion outright -- the raw ``(r, t, p)``
    triple becomes the points array verbatim -- and stamps
    ``MESH_FRAME='spherical'`` instead, so :meth:`QtPlot3d.add_mesh`
    still sees a matching, no-op frame.

    Parameters
    ----------
    r, t, p : ndarray
        The point coordinate arrays, spherical (R_sun / rad).
    faces : ndarray
        1-D int VTK face connectivity (``SurfaceDataset.faces``).
    data : ndarray or None
        Point scalar values, or ``None`` for a mesh-variant surface.
    dataid : str
        The scalar array's name.
    frame : str, optional
        The owning viewport's coordinate frame -- ``"cartesian"``
        (default) or ``"spherical"``.

    Returns
    -------
    pyvista.PolyData
        Points cast to float32; ``faces`` unconverted (already integer
        indices).
    """
    if frame == "spherical":
        points = np.column_stack([np.asarray(r), np.asarray(t), np.asarray(p)])
    else:
        x, y, z = spherical_to_cartesian(np.asarray(r), np.asarray(t), np.asarray(p))
        points = np.column_stack([x, y, z])
    poly = pv.PolyData(points.astype(np.float32), faces=np.asarray(faces))
    poly.user_dict.update(MESH_FRAME=frame)
    if data is not None:
        poly[dataid] = np.asarray(data, dtype=np.float32).reshape(-1)
    return poly


def scalar_bar_position(index: int) -> tuple[float, float]:
    """The ``(x, y)`` normalized-viewport position of the ``index``-th
    stacked scalar bar: ``x`` and the first bar's ``y`` come from
    ``METRICS["scalar_bar_x"/"scalar_bar_y0"]``, each later bar offset
    by ``METRICS["scalar_bar_dy"]`` -- factored out of
    :meth:`QtPlot3d._adjust_scalar_bars` as a pure function so the
    layout tests headless without a live scalar-bar actor.

    ``METRICS`` lives in ``views.style`` (Qt-backed, TOML-overridable),
    imported here only inside this function body -- this module's own
    import must stay Qt-free, and this is the one moved helper whose
    logic genuinely needs a views-layer value; no headless caller
    (:class:`OffscreenViewport`, the CLI/animation runner) ever calls
    it, so the deferred import never actually runs off the GUI path.
    """
    from ..views.style import METRICS

    x = float(METRICS["scalar_bar_x"])
    y0 = float(METRICS["scalar_bar_y0"])
    dy = float(METRICS["scalar_bar_dy"])
    return x, y0 + index * dy


def apply_scalar_bar_fonts(plotter: Any, title_size: int, label_size: int) -> None:
    """Set every live scalar bar's title font to ``title_size`` and its
    label/annotation fonts to ``label_size``, unconstrained so VTK does
    not shrink them to fit the bar (pyvista only does this at
    ``add_scalar_bar`` time, and only from theme values fixed then --
    this makes a Settings > Plotter edit of ``font.title_size`` /
    ``font.label_size`` reach bars that already exist).  A plotter
    without a scalar-bar manager is a no-op."""
    bars = getattr(plotter, "scalar_bars", None)
    if bars is None:
        return
    for bar in dict(bars).values():
        bar.SetUnconstrainedFontSize(True)
        bar.GetTitleTextProperty().SetFontSize(title_size)
        bar.GetLabelTextProperty().SetFontSize(label_size)
        bar.GetAnnotationTextProperty().SetFontSize(label_size)


def apply_plotter_theme(plotter: Any) -> None:
    """Copy every curated pyvista theme field (:data:`~_pva.base.
    plotter_theme.PLOTTER_SPECS`) from ``pv.global_theme`` onto
    ``plotter.theme`` (this plotter's own copy -- pyvista 0.48 rejects
    assigning ``plotter.theme = ...`` wholesale, so every field is
    mutated in place instead) and re-apply the parts a theme edit must
    reach immediately: the background, scalar-bar fonts, anti-aliasing,
    and -- if the orientation-axes widget is currently shown -- its
    colors (``show_axes`` reuses an existing widget and never re-reads
    the theme on its own).  Called once at plotter construction
    (:meth:`PvaPlotMixin.init_pva_plotter`) and again by
    :meth:`PlotViewport.apply_theme` on every Settings > Plotter
    Save."""
    theme = plotter.theme
    for spec in PLOTTER_SPECS:
        theme_set(theme, spec.key, plotter_value(spec.key))
    plotter.set_background(theme.background.hex_rgb)
    apply_scalar_bar_fonts(
        plotter, int(theme.font.title_size), int(theme.font.label_size)
    )
    kind = theme.anti_aliasing
    if kind:
        plotter.enable_anti_aliasing(kind, multi_samples=theme.multi_samples)
    else:
        plotter.disable_anti_aliasing()
    renderer = getattr(plotter, "renderer", None)
    if renderer is not None and renderer.axes_enabled:
        plotter.add_axes(
            x_color=theme.axes.x_color.hex_rgb,
            y_color=theme.axes.y_color.hex_rgb,
            z_color=theme.axes.z_color.hex_rgb,
            box=theme.axes.box,
        )


def purge_scalar_bars(plotter: Any, actor: Any) -> None:
    """Drop ``actor``'s mapper from every scalar bar the plotter tracks
    and remove each bar left with no mapper.

    What pyvista's ``remove_actor`` is meant to do itself: in pyvista
    0.48 ``ScalarBars._remove_mapper_from_plotter`` returns after
    inspecting only the *first* registered bar title, so an actor
    colored by any later title (a second Plot's ``dataid``) leaves its
    bar behind when the actor goes -- visibly, every previous session's
    bars survive a session/template load's :meth:`PlotViewport.
    clear_scene`.  Reads the manager's mapper lists directly (there is
    no public per-mapper API) and removes through the public
    ``remove_scalar_bar``; a plotter without a scalar-bar manager (the
    test stubs) is a no-op."""
    bars = getattr(plotter, "scalar_bars", None)
    mappers_by_title = getattr(bars, "_scalar_bar_mappers", None)
    if mappers_by_title is None:
        return
    try:
        mapper = actor.GetMapper()
    except AttributeError:
        return
    for title in list(mappers_by_title):
        mappers = mappers_by_title[title]
        with contextlib.suppress(ValueError):
            mappers.remove(mapper)
        if not mappers:
            bars.remove_scalar_bar(title, render=False)


def letterbox_width(height: int, aspect: float) -> int:
    """The even pixel width a render window of ``height`` needs to show
    ``aspect`` (horizontal:vertical), never below 2.  Rounding to even
    keeps every frame encodable by chroma-subsampled codecs (libx264
    with ``yuv420p`` rejects odd dimensions); the aspect error is at
    most half a pixel."""
    width = round(height * aspect)
    width += width % 2
    return max(width, 2)


def letterbox_margins(
    aspect: float | None, width: int, height: int
) -> tuple[int, int, int, int]:
    """The ``(left, top, right, bottom)`` pixel margins of the largest
    centered rectangle of horizontal:vertical ``aspect`` that fits
    inside a ``width`` x ``height`` box -- the pure geometry behind
    :meth:`PlotViewport.set_letterbox` (Qt layout content margins,
    never a VTK renderer-viewport trick).

    ``(0, 0, 0, 0)`` for ``aspect`` ``None``, non-finite, zero, or
    negative, or for a non-positive ``width``/``height`` -- every one
    of those is "no letterbox", never an error.

    Rounding is symmetric: an odd leftover pixel goes to the
    right/bottom margin (``total // 2`` to the near side, the
    remainder to the far side).
    """
    if aspect is None or not math.isfinite(aspect) or aspect <= 0:
        return (0, 0, 0, 0)
    if width <= 0 or height <= 0:
        return (0, 0, 0, 0)
    if width / height >= aspect:
        # Height is the limiting dimension -- margins land left/right.
        total = round(width - height * aspect)
        left = total // 2
        return (left, 0, total - left, 0)
    # Width is the limiting dimension -- margins land top/bottom.
    total = round(height - width / aspect)
    top = total // 2
    return (0, top, 0, total - top)


def set_los_view_embedded(
    plotter: Any, x0: float, x1: float, y0: float, y1: float
) -> None:
    """``ObserverMixin.observer_los_view``'s setter body (pyvisual's
    ``mixins.py``), minus its ``self.window_size = ...`` line: sets
    ``camera.view_angle`` to ``|y1 - y0|`` and the focal point to the
    Thomson-sphere intersection of the LOS centered on ``((x0 + x1) /
    2, (y0 + y1) / 2)`` (:func:`~pyvisual.utils.geometry.
    thompson_sphere`), for the observer position/orientation ``plotter``
    already carries.

    The mixin's own setter also resizes the render window to match the
    requested aspect ratio (``(x1 - x0) / (y1 - y0)``) -- appropriate
    for a plain pyvista window it fully owns, but an embedded
    :class:`~_pva.views.viewport.QtPlot3d` widget's size is the Qt
    layout's to set, not the plotter's; resizing the render window
    there would fight the live widget on every call.
    :meth:`~_pva.views.viewport.QtPlot3d.observer_los_view`'s setter
    uses this function instead of the inherited one -- this setter
    itself never touches ``window_size``.  ``(x0, x1)``'s *aspect* is
    still honored exactly, just not by this function: the owning
    :class:`~_pva.views.viewport.PlotViewport` shapes the widget to
    that aspect via Qt layout margins instead (:func:`letterbox_margins`,
    :meth:`~_pva.views.viewport.PlotViewport.set_letterbox`), so the
    render window *is* the requested aspect by the time this setter's
    math runs -- an :class:`OffscreenPlot3d` behind :class:`OffscreenViewport`
    honors the same aspect by directly resizing ``plotter.window_size``
    instead (:meth:`OffscreenViewport._apply_letterbox`).
    """
    elongation = (x0 + x1) / 2
    altitude = (y0 + y1) / 2
    radius, t, p = cartesian_to_spherical(*plotter.camera.position)
    latitude = 90 - np.rad2deg(t)
    longitude = clip_angle(np.rad2deg(p), max_value=180)
    plotter.camera.view_angle = abs(y1 - y0)
    fp = thompson_sphere(
        elongation,
        altitude,
        longitude,
        latitude,
        radius,
        plotter.observer_orientation.p_angle,
    )
    plotter.camera.focal_point = fp


# ---------------------------------------------------------------------------
# The pyvisual Plot3d behavior common to Qt-embedded and offscreen plotters
# ---------------------------------------------------------------------------


class PvaPlotMixin:
    """The pyvisual ``Plot3d`` API overrides shared by a Qt-embedded
    plotter (``views.viewport.QtPlot3d``) and an offscreen one
    (:class:`OffscreenPlot3d`): the rtp -> xyz plotter boundary
    (``add_mesh`` / ``add_composite`` / ``add_surface_mesh`` /
    ``add_mesh_dataset``), the embedded-safe ``observer_los_view``
    setter override, and the theme-seeding construction step
    (:meth:`init_pva_plotter`).  ``add_volume_dataset`` is the one
    entry point that deliberately stays *off* the rtp -> xyz boundary
    -- a `~_pva.base.dataset.VolumeDataset` is Cartesian by
    construction and never touches ``apply_mesh_transform``.

    Never mixed in on its own -- both concrete plotters mix it in
    ahead of ``ObserverMixin``/``GeometryMixin``/``GridMeshMixin``/
    ``StackMeshMixin`` and their own VTK-backed base class (Method
    Resolution Order carries every ``add_*``/``observer_los_view``
    override here first)."""

    #: Class-level fallback ("XYZ Plotter" behavior) -- ``init_pva_
    #: plotter``'s ``frame`` argument overrides it per instance, so
    #: ``self.PLOTTER_FRAME`` always reflects the owning Plotter node's
    #: actual type.
    PLOTTER_FRAME = "cartesian"

    def init_pva_plotter(self, frame: str | None) -> None:
        """Common plotter-construction step: stamp the instance
        ``PLOTTER_FRAME`` (when given), seed the camera-observer
        bookkeeping ``ObserverMixin`` expects
        (``_camera_update_observer = None``, matching pyvisual's own
        ``Plot3d.__init__``), and seed this plotter's theme from the
        Settings > Plotter model (:func:`apply_plotter_theme`) --
        background, text, colors, and rendering options alike."""
        if frame is not None:
            self.PLOTTER_FRAME = frame
        self._camera_update_observer = None
        apply_plotter_theme(self)

    def _apply_viewport_font(self) -> None:
        """Push this plotter's theme title/label sizes onto every
        scalar bar already shown -- called at construction (via
        :func:`apply_plotter_theme`) and from a live background/theme
        refresh."""
        apply_scalar_bar_fonts(
            self, int(self.theme.font.title_size), int(self.theme.font.label_size)
        )

    @property
    def observer_los_view(self) -> tuple[float, float, float, float]:
        """``ObserverMixin.observer_los_view``, with a setter override
        (see :func:`set_los_view_embedded`) that skips the inherited
        setter's render-window resize -- an embedded widget's size is
        the Qt layout's to set, and :class:`OffscreenPlot3d`'s window
        resize for the same aspect happens at the owning
        :class:`OffscreenViewport` layer instead.
        ``observer_fov_view``'s setter (``ObserverMixin``, unoverridden)
        chains through ``self.observer_los_view = ...``, so it picks
        this override up automatically via Python's normal attribute
        lookup."""
        return ObserverMixin.observer_los_view.fget(self)

    @observer_los_view.setter
    def observer_los_view(self, args: tuple[float, float, float, float]) -> None:
        x0, x1, y0, y1 = args
        set_los_view_embedded(self, x0, x1, y0, y1)
        self.render()

    def add_mesh(
        self, mesh: Any, *args: Any, frame: str | None = None, **kwargs: Any
    ) -> pv.Actor:
        """Add a mesh, converting its points from ``frame`` to Cartesian
        if needed (the rtp -> xyz plotter boundary)."""
        if isinstance(mesh, (str, Path)):
            mesh = pv.read(mesh)  # type: ignore[assignment]
        mesh = validate_mesh_type(mesh)
        if isinstance(mesh, (pv.MultiBlock, pv.PartitionedDataSet)):
            return super().add_mesh(mesh, *args, **kwargs)
        mesh = self._restamp_frame(mesh, apply_mesh_transform(mesh, frame, self.PLOTTER_FRAME))
        return super().add_mesh(mesh, *args, **kwargs)

    def _restamp_frame(self, source: Any, converted: Any) -> Any:
        """Stamp ``converted``'s ``MESH_FRAME`` with the plotter frame
        when ``apply_mesh_transform`` produced a converted copy (its
        points now live in ``PLOTTER_FRAME``, but the copy inherits the
        source's stale stamp).  Anything that later re-adds the
        rendered dataset through :meth:`add_mesh` -- pyvista's own
        picked-mesh highlight does exactly this -- would otherwise
        convert the already-converted points a second time.  The
        caller's own mesh is never touched: ``converted is source``
        means no transform happened and nothing is stamped."""
        if converted is source:
            return converted
        if isinstance(converted, pv.MultiBlock):
            for i, block in enumerate(converted):
                if block is not None:
                    block.user_dict.update(MESH_FRAME=self.PLOTTER_FRAME)
                    converted[i] = block
            return converted
        converted.user_dict.update(MESH_FRAME=self.PLOTTER_FRAME)
        return converted

    def add_composite(
        self, dataset: Any, *args: Any, frame: str | None = None, **kwargs: Any
    ) -> Any:
        """Add a composite dataset, converting its points to Cartesian
        if needed."""
        mesh = validate_mesh_type(dataset)
        if not isinstance(mesh, (pv.MultiBlock, pv.PartitionedDataSet)):
            return super().add_mesh(mesh, *args, **kwargs)
        mesh = self._restamp_frame(mesh, apply_mesh_transform(mesh, frame, self.PLOTTER_FRAME))
        return super().add_composite(mesh, *args, **kwargs)

    def add_surface_mesh(
        self,
        r: np.ndarray,
        t: np.ndarray,
        p: np.ndarray,
        data: np.ndarray | None = None,
        /,
        faces: np.ndarray | None = None,
        dataid: str = "Data",
        **kwargs: Any,
    ) -> pv.Actor:
        """Add a `SurfaceDataset`'s own native faces (no reconstruction).

        Follows the pyvisual ``add_*`` positional convention
        (``r, t, p, data=None, /, ...``, SCHEMA, Leaves): builds the
        polydata via :func:`surface_polydata` and adds it through
        :meth:`add_mesh`, coloring by ``dataid`` when ``data`` is given
        -- unless ``kwargs`` already carries its own ``scalars=``
        (explicit RGBA coloring's ``scalars=<uint8
        array>``, injected by :func:`render_call_kwargs`), which always
        wins.
        """
        poly = surface_polydata(r, t, p, faces, data, dataid, frame=self.PLOTTER_FRAME)
        scalars = kwargs.pop("scalars", dataid if data is not None else None)
        return self.add_mesh(poly, scalars=scalars, **kwargs)

    def add_surface(
        self,
        r: np.ndarray,
        t: np.ndarray,
        p: np.ndarray,
        data: np.ndarray | None = None,
        /,
        axis: int = 0,
        dataid: str = "Data",
        method: str = "delaunay_2d",
        **kwargs: Any,
    ) -> pv.Actor:
        """Reconstruct a surface through a point stack, dropping every
        non-finite point first.

        pyvisual's ``add_surface`` hands the whole stack to the chosen
        reconstruction. A NaN-padded stack (traced field lines are padded
        to the longest trace) then sends NaN coordinates into VTK's
        Delaunay triangulation, which never returns on them and freezes
        the application. Only points with all three coordinates finite
        reach the reconstruction, as a flat point cloud with their
        ``data`` samples aligned by the same mask after pyvisual's own
        ``axis`` reordering -- the reconstruction treats the stack as a
        point cloud anyway, so the stacking structure carries nothing.

        Raises
        ------
        ValueError
            When fewer than three finite points remain.
        """
        r, t, p = parse_stack_mesh(np.asarray(r), np.asarray(t), np.asarray(p))
        flat = tuple(
            np.moveaxis(np.asarray(a, dtype=np.float64), axis, 0).ravel()
            for a in (r, t, p)
        )
        finite = np.isfinite(flat[0]) & np.isfinite(flat[1]) & np.isfinite(flat[2])
        kept = int(finite.sum())
        if kept < 3:
            raise ValueError(
                "surface reconstruction needs at least three finite points; "
                f"got {kept} of {finite.size}"
            )
        if data is not None:
            data = parse_data(np.asarray(data), r.shape, axis)[finite]
        r1, t1, p1 = (a[finite] for a in flat)
        return super().add_surface(
            r1, t1, p1, data, axis=0, dataid=dataid, method=method, **kwargs
        )

    def add_mesh_dataset(
        self,
        mesh: Any,
        /,
        dataid: str = "",
        style: str = "surface",
        **kwargs: Any,
    ) -> pv.Actor:
        """Add a native ``dataset(mesh)`` payload: unlike every
        other ``add_*`` call, the single positional argument is
        already a real pyvista mesh, not raw ``(r, t, p, data)``
        arrays -- :meth:`add_mesh` (which reads the mesh's own
        ``MESH_FRAME`` and does rtp -> xyz itself) does the rest, with
        ``dataid`` (blank = solid) as the ``scalars`` selection -- unless
        ``kwargs`` already carries its own ``scalars=`` (explicit
        RGBA coloring), which always wins.
        """
        scalars = kwargs.pop("scalars", dataid or None)
        return self.add_mesh(mesh, scalars=scalars, style=style, **kwargs)

    def add_volume_dataset(
        self,
        image: Any,
        /,
        dataid: str = "",
        **kwargs: Any,
    ) -> pv.Volume:
        """Add a native ``dataset(volume)`` payload (SCHEMA §
        ``dataset(volume)``): unlike every other ``add_*`` call, the
        single positional argument is already a real pyvista
        `~pyvista.ImageData` -- Cartesian by construction, so it is
        **never** routed through :meth:`add_mesh` /
        ``apply_mesh_transform`` (there is no rtp frame to convert
        from).

        The resolved array's non-finite (NaN, "outside the source
        grid's domain") samples are filled -- on a shallow copy, the
        original ``image`` is untouched -- with ``clim[0]`` when
        ``kwargs`` carries an explicit ``clim``, else the array's own
        finite minimum: pyvista's volume mappers cannot take NaN
        directly, and the minimum maps to the transparent end of the
        ``linear``/``sigmoid`` opacity transfer functions.
        ``pickable`` defaults to False (point/cell pickers do not hit
        volumes anyway; this keeps Pick Mesh from ever firing a
        volume's source dataset).

        Raises
        ------
        ValueError
            On a spherical (RTP) ``PLOTTER_FRAME`` (a Cartesian cube
            has no meaning there), or when the resolved array is all
            NaN (the patch lies entirely outside the source grid).
        """
        if self.PLOTTER_FRAME != "cartesian":
            raise ValueError(
                "volume rendering requires a Cartesian Plotter (the RTP "
                "Plotter cannot show a dataset(volume))"
            )
        names = tuple(image.point_data.keys())
        name = _strip_unit_suffix(dataid) if dataid else None
        if name not in names:
            name = names[0] if names else None
        if name is None:
            raise ValueError("the volume patch carries no value array to render")
        image = image.copy(deep=False)
        array = np.asarray(image.point_data[name])
        finite = array[np.isfinite(array)]
        if finite.size == 0:
            raise ValueError("the volume patch lies entirely outside the grid")
        clim = kwargs.get("clim")
        fill = float(clim[0]) if clim else float(finite.min())
        image.point_data[name] = np.where(np.isfinite(array), array, fill)
        kwargs.setdefault("pickable", False)
        return self.add_volume(image, scalars=name, **kwargs)


class OffscreenPlot3d(
    PvaPlotMixin,
    ObserverMixin,
    GeometryMixin,
    GridMeshMixin,
    StackMeshMixin,
    pv.Plotter,
):
    """The headless twin of ``views.viewport.QtPlot3d``: the same
    pyvisual ``Plot3d`` API (:class:`PvaPlotMixin`) over a plain
    off-screen ``pyvista.Plotter`` instead of pyvistaqt's
    ``QtInteractor`` -- no Qt event loop, no VTK render window shown
    anywhere, safe to construct in a headless CLI process or a
    ``multiprocessing`` worker."""

    def __init__(self, *, frame: str, window_size: tuple[int, int]) -> None:
        super().__init__(off_screen=True, window_size=window_size)
        self.init_pva_plotter(frame)


# ---------------------------------------------------------------------------
# Camera-spec / Plotter-params application (pure over a duck-typed plotter)
# ---------------------------------------------------------------------------


def apply_camera_spec(
    plotter: Any,
    spec: CameraSpec,
    *,
    frame: str = "cartesian",
    letterbox: Callable[[float | None], None] | None = None,
) -> None:
    """Apply an **active** Camera node's spec to ``plotter``,
    idempotently -- the body of ``_PickArming.apply_camera``, factored
    out so a headless runner drives the exact same logic the live
    viewport does.

    Positional properties are (r, t, p) per the coordinate
    convention and convert to Cartesian here, at the plotter
    boundary, like any actor; ``None`` leaves the plotter's current
    value.  Inactive specs are ignored (the free interactive camera
    applies; single-active enforcement is a controller concern).

    The one documented apply order (mirrored by the Camera pane's
    ``CameraObserver.apply_state``):

    1. ``position`` -> ``camera.position``.
    2. Focus:

       - ``"explicit"``: ``focal`` -> ``camera.focal_point``, then
         ``p_angle`` (whenever not ``None``) via
         :func:`~_pva.base.observer.set_orientation` -- focal point
         first so the roll it derives reflects the *new* focal
         point, not a stale one. Then ``letterbox`` (if given) is
         called with ``None`` (an explicit focus never constrains the
         aspect).
       - ``"los"``/``"fov"``: the LOS view is resolved once --
         ``los_view`` directly, or the observer distance (the
         Cartesian norm of the just-applied ``camera.position``)
         converted via :func:`~_pva.base.observer.fov_to_los` (a
         ``ValueError`` propagates) -- then the pair ``p_angle`` ->
         :func:`~_pva.base.observer.set_orientation` (whenever not
         ``None``) followed by ``set_los_view_embedded(plotter, *los)``
         runs **twice**: the first pass's ``set_los_view_embedded``
         moves the focal point, which the second pass's
         orientation/LOS re-reads, converging the roll exactly
         (measured residual ~0.002° off-center after a single pass).
         Then ``letterbox`` (if given) is called with
         :func:`~_pva.base.observer.los_aspect` of the applied ``los``
         (always 1.0 for ``"fov"``, since
         :func:`~_pva.base.observer.fov_to_los` is always square).
    3. ``plotter.render()``.

    The node never touches projection mode or zoom: the plotter
    keeps whatever the user set interactively, and in
    ``"explicit"`` mode ``camera.view_angle`` is left untouched.

    On a ``"spherical"`` viewport (``frame``): ``position`` /
    ``focal`` apply raw -- no :func:`~pyvisual.core.parsers.
    spherical_to_cartesian` -- and ``focus_mode``/``p_angle`` are
    ignored outright (LOS/FOV and p-angle-relative-to-solar-north both
    need real solar-frame Cartesian geometry the raw viewport does not
    have; a no-op, not an exception, mirroring the Camera tab's own
    disabled controls for the same reason).

    Parameters
    ----------
    plotter : object
        Anything exposing ``camera`` (``position``/``focal_point``/
        ``up``/``view_angle``), ``observer_orientation`` (settable),
        and ``render()``.
    frame : str, optional
        ``"cartesian"`` (default) or ``"spherical"``.
    letterbox : callable, optional
        ``letterbox(aspect)`` -- arms (a positive finite float) or
        clears (``None``) the owning viewport's letterbox.  ``None``
        (the default) makes every such call a no-op.
    """
    if not spec.active:
        return
    camera = plotter.camera
    raw = frame == "spherical"
    if spec.position is not None:
        pos = spec.position if raw else spherical_to_cartesian(*spec.position)
        camera.position = tuple(float(c) for c in pos)
    los: tuple[float, float, float, float] | None = None
    if raw:
        if spec.focal is not None:
            camera.focal_point = tuple(float(c) for c in spec.focal)
        if letterbox is not None:
            letterbox(None)
    elif spec.focus_mode == "explicit":
        if spec.focal is not None:
            camera.focal_point = tuple(
                float(c) for c in spherical_to_cartesian(*spec.focal)
            )
        if spec.p_angle is not None:
            set_orientation(plotter, spec.p_angle)
        if letterbox is not None:
            letterbox(None)
    else:
        if spec.focus_mode == "los":
            los = spec.los_view
        else:
            d_obs = float(np.linalg.norm(camera.position))
            los = fov_to_los(spec.fov_rmin, d_obs)
        for _ in range(2):  # convergence pass, see the docstring above
            if spec.p_angle is not None:
                set_orientation(plotter, spec.p_angle)
            set_los_view_embedded(plotter, *los)
        if letterbox is not None:
            letterbox(los_aspect(los))
    plotter.render()


def apply_plotter_params(viewport: Any, node: PlotterNode) -> None:
    """Apply a Plotter node's plain viewport-appearance params --
    background, axes, sun glyph, grid lines, depth peeling -- to
    ``viewport``, the render-only tail of
    ``ViewportController.apply_plotter_settings``
    factored out so a headless runner can apply exactly these without
    the rest of that method's live-arming/camera-event machinery
    (pick chords, camera events -- meaningless without a GUI).

    Parameters
    ----------
    viewport : object
        Anything exposing ``set_background(str | None)``,
        ``set_show_axes(bool)``, ``set_show_sun(bool)``,
        ``set_grid_lines(GridLinesSpec | None)``, and
        ``set_depth_peeling(bool, int, float)`` -- both
        ``views.viewport.PlotViewport`` and :class:`OffscreenViewport`
        satisfy this duck.
    node : PlotterNode
        The Plotter node whose params drive the call; ``show_sun`` and
        ``show_grid`` are applied only when present (an
        ``RTPPlotterNode`` has neither param).
    """
    params = node.params
    viewport.set_background(params["background"].value or None)
    viewport.set_show_axes(bool(params["show_axes"].value))
    if "show_sun" in params:
        viewport.set_show_sun(bool(params["show_sun"].value))
    if "show_grid" in params:
        viewport.set_grid_lines(node.grid_lines_spec())
    viewport.set_depth_peeling(
        bool(params["depth_peeling"].value),
        int(params["peels"].value or 0),
        float(params["occlusion_ratio"].value or 0.0),
    )


# ---------------------------------------------------------------------------
# OffscreenViewport: the headless twin of views.viewport.PlotViewport
# ---------------------------------------------------------------------------


class OffscreenViewport:
    """The headless twin of ``views.viewport.PlotViewport``: the same
    actor-lifecycle duck names a controller/headless runner uses
    (``execute_spec``/``remove_actor``/``apply_camera``/
    ``set_background``/``set_show_axes``/``set_show_sun``/
    ``set_grid_lines``/``set_depth_peeling``), over an
    :class:`OffscreenPlot3d` instead of a Qt-embedded one.

    No pending/opacity bookkeeping -- that concept (a recomputing
    node's actor staying visible, optionally dimmed while pending)
    exists only for the live, interactively-watched viewport; a
    headless render either shows a node's actor or does not.
    ``set_mode_hint``/``set_pick_chords``/``enable_camera_events``/
    ``disable_camera_events`` are not implemented -- Macro Mode's
    corner hint, pick arming, and camera-event emission have no
    headless meaning; a headless runner applies plain viewport params
    via :func:`apply_plotter_params`, never the live
    ``apply_plotter_settings``.

    Parameters
    ----------
    frame : str
        ``"cartesian"`` or ``"spherical"``.
    window_size : (int, int)
        The plotter's render-window size in pixels -- also the size
        :meth:`_apply_letterbox` restores once a LOS/FOV letterbox
        clears.
    """

    def __init__(
        self, *, frame: str = "cartesian", window_size: tuple[int, int]
    ) -> None:
        self._frame = frame
        self.plotter = OffscreenPlot3d(frame=frame, window_size=window_size)
        self._base_window_size = tuple(window_size)
        self._actors: dict[int, pv.Actor] = {}
        self._has_fit = False
        self._sun_actor: pv.Actor | None = None
        self._grid_actor: pv.Actor | None = None

    # -- frame -------------------------------------------------------------

    @property
    def frame(self) -> str:
        """This viewport's coordinate frame -- ``"cartesian"`` or
        ``"spherical"``."""
        return self._frame

    def set_frame(self, frame: str) -> None:
        """Switch this viewport's coordinate frame: clears every
        tracked actor and the sun glyph/grid lines/letterbox, and resets the
        one-shot camera-fit flag, mirroring ``PlotViewport.set_frame``
        minus its Qt-widget bookkeeping.  A no-op when ``frame``
        already matches."""
        if frame == self._frame:
            return
        self._frame = frame
        self.plotter.PLOTTER_FRAME = frame
        for node_id in list(self._actors):
            self.remove_actor(node_id)
        self._has_fit = False
        self.set_show_sun(False)
        self.set_grid_lines(None)
        self._apply_letterbox(None)

    # -- actor lifecycle -----------------------------------------------------

    def execute_spec(self, spec: RenderSpec) -> pv.Actor | None:
        """Execute one render spec: drop the node's previous actor,
        then dispatch ``spec.call`` with the declared args and the
        sparse passthrough overrides -- mirrors ``PlotViewport.
        execute_spec`` minus the pending-dimming bookkeeping, which has
        no headless meaning.

        Returns
        -------
        pv.Actor or None
            The new actor, or ``None`` when ``spec.visible`` is False.
        """
        self.remove_actor(spec.node_id)
        if not spec.visible:
            return None
        args = render_call_arrays(spec)
        method = getattr(self.plotter, spec.call)
        kwargs = render_call_kwargs(spec, first_actor=not self._has_fit)
        actor = method(*args, **kwargs)
        self._has_fit = True
        self._actors[spec.node_id] = actor
        return actor

    def remove_actor(self, node_id: int) -> None:
        """Drop the actor owned by ``node_id``, if any, and purge its
        scalar bars (:func:`purge_scalar_bars`)."""
        actor = self._actors.pop(node_id, None)
        if actor is not None:
            self.plotter.remove_actor(actor)
            purge_scalar_bars(self.plotter, actor)

    # -- camera --------------------------------------------------------------

    def apply_camera(self, spec: CameraSpec) -> None:
        """Apply an **active** Camera node's spec to the plotter --
        delegates to :func:`apply_camera_spec`, letterboxing by
        resizing the render window itself (:meth:`_apply_letterbox`)
        rather than Qt layout margins."""
        apply_camera_spec(
            self.plotter, spec, frame=self._frame, letterbox=self._apply_letterbox
        )

    def _apply_letterbox(self, aspect: float | None) -> None:
        """Resize the render window to ``aspect`` at the base window's
        height, or restore the base window size for ``aspect is
        None``.  The letterboxed width is rounded to an even pixel
        count (:func:`letterbox_width`): chroma-subsampled video codecs
        reject odd frame dimensions, and a half-pixel aspect error is
        invisible."""
        height = self._base_window_size[1]
        if aspect is None:
            self.plotter.window_size = self._base_window_size
            return
        self.plotter.window_size = (letterbox_width(height, aspect), height)

    # -- export --------------------------------------------------------------

    def screenshot(
        self,
        path: Any,
        *,
        scale: int | None = None,
        transparent_background: bool | None = None,
    ) -> Path:
        """Capture the viewport to ``path`` (PNG); returns the written
        path.  ``self.plotter.render()`` runs first -- pyvista only
        actually renders itself on first use, so a viewport that has
        never rendered since its last state change would otherwise
        screenshot stale content."""
        out = Path(path)
        self.plotter.render()
        self.plotter.screenshot(
            str(out), transparent_background=transparent_background, scale=scale
        )
        return out

    # -- viewport settings (SCHEMA, Plotter params) ---------------------------

    def set_background(self, color: str | None) -> None:
        """Set (or, blank, reset to the plotter theme's own
        background) the viewport's background color."""
        self.plotter.set_background(color or self.plotter.theme.background.hex_rgb)
        self.plotter._apply_viewport_font()

    def set_show_axes(self, show: bool) -> None:
        """Toggle the orientation axes widget."""
        if show:
            self.plotter.show_axes()
        else:
            self.plotter.hide_axes()

    def set_show_sun(self, show: bool) -> None:
        """Toggle the sun glyph (``pyvisual`` ``add_sun``)."""
        if show:
            if self._sun_actor is None:
                self._sun_actor = self.plotter.add_sun()
        elif self._sun_actor is not None:
            self.plotter.remove_actor(self._sun_actor)
            self._sun_actor = None

    def set_grid_lines(self, spec: GridLinesSpec | None) -> None:
        """Show (``spec``) or remove (``None``) the structured spherical
        grid lines (``pyvisual`` ``add_grid``), replacing any grid
        already drawn; a ``None`` color / line width keeps pyvisual's
        default."""
        if self._grid_actor is not None:
            self.plotter.remove_actor(self._grid_actor)
            self._grid_actor = None
        if spec is None:
            return
        kwargs: dict[str, Any] = {}
        if spec.color is not None:
            kwargs["color"] = spec.color
        if spec.line_width is not None:
            kwargs["line_width"] = spec.line_width
        self._grid_actor = self.plotter.add_grid(spec.r, spec.t, spec.p, **kwargs)

    def set_depth_peeling(
        self, enabled: bool, peels: int, occlusion_ratio: float
    ) -> None:
        """Toggle depth peeling -- best effort: any plotter fault here
        is swallowed, never raised (mirrors ``PlotViewport.
        set_depth_peeling``)."""
        with contextlib.suppress(Exception):
            if enabled:
                self.plotter.enable_depth_peeling(
                    number_of_peels=peels, occlusion_ratio=occlusion_ratio
                )
            else:
                self.plotter.disable_depth_peeling()

    # -- lifecycle -------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying plotter, releasing its render window."""
        self.plotter.close()
